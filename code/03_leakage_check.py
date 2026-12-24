"""Data-leakage check between training and test material.
1) exact duplicates (SHA-1 of file bytes); 2) near-duplicate images (perceptual hash, Hamming <= 6),
   which catches augmented copies (flip/brightness/crop) of the same photo; 3) audio: test clips cut
   from the same source recording as training clips (match on source-file stem / session id, plus
   near-identical log-mel fingerprints).
Usage: python 03_leakage_check.py --train_img DIR --test_img DIR --train_wav DIR --test_wav DIR
pip install imagehash pillow librosa
"""
import argparse, hashlib, pathlib, numpy as np, pandas as pd
from PIL import Image, ImageOps
import imagehash, librosa

def sha(p): return hashlib.sha1(pathlib.Path(p).read_bytes()).hexdigest()
def files(d, ext): return [p for p in pathlib.Path(d).rglob("*") if p.suffix.lower() in ext]

def image_check(tr, te, thr=6):
    H = {}
    for p in tr:
        im = Image.open(p).convert("RGB")
        H[p] = [imagehash.phash(im), imagehash.phash(ImageOps.mirror(im))]   # flip-invariant
    trs = {sha(p) for p in tr}; rows = []
    for q in te:
        hq = imagehash.phash(Image.open(q).convert("RGB"))
        d = min((min(hq - h[0], hq - h[1]), p) for p, h in H.items())
        rows.append(dict(test=str(q), exact_dup=sha(q) in trs, nearest_train=str(d[1]), hamming=int(d[0]), near_dup=d[0] <= thr))
    return pd.DataFrame(rows)

def fp(p):
    y, sr = librosa.load(p, sr=16000, mono=True, duration=2.0)
    m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40)); v = m.flatten()
    return (v - v.mean()) / (v.std() + 1e-9)

def audio_check(tr, te, r_thr=0.98):
    F = np.stack([fp(p) for p in tr]); trs = {sha(p) for p in tr}
    stem = lambda p: p.stem.split("_")[0]   # ADAPT: how session/source id is encoded in file names
    tr_sessions = {stem(p) for p in tr}; rows = []
    for q in te:
        f = fp(q); L = min(len(f), F.shape[1]); r = (F[:, :L] @ f[:L]) / L
        rows.append(dict(test=str(q), exact_dup=sha(q) in trs, same_session=stem(q) in tr_sessions, max_corr=float(r.max()), near_dup=r.max() >= r_thr))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ["train_img", "test_img", "train_wav", "test_wav"]: a.add_argument("--" + k)
    a = a.parse_args(); IMG = {".png", ".jpg", ".jpeg"}
    if a.train_img:
        r = image_check(files(a.train_img, IMG), files(a.test_img, IMG)); r.to_csv("leakage_images.csv", index=False)
        print("images: test=%d exact=%d near-dup=%d" % (len(r), r.exact_dup.sum(), r.near_dup.sum()))
    if a.train_wav:
        r = audio_check(files(a.train_wav, {".wav"}), files(a.test_wav, {".wav"})); r.to_csv("leakage_audio.csv", index=False)
        print("audio: test=%d exact=%d same-session=%d near-dup=%d" % (len(r), r.exact_dup.sum(), r.same_session.sum(), r.near_dup.sum()))

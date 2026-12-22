"""12_transfer_onset.py <repo> <results> - (a) per-recording signal statistics that explain the
validation-to-test drop; (b) onset test: a 2-s analysis window that contains drone sound only in its
last fraction f (no-drone clip followed by drone clip of the same session) -> audio detection vs f."""
import sys, os, json, re, numpy as np, pandas as pd, soundfile as sf, librosa, torch, joblib, warnings
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings("ignore"); torch.set_num_threads(4)
REPO, R = sys.argv[1:3]
nb = json.load(open(os.path.join(REPO, "multimodal_test.ipynb"), encoding="utf-8")); src = "".join(nb["cells"][3]["source"]).split("# --- 1.2")[0]
import torch.nn as nn, torch.nn.init as init
exec(src); W = os.path.join(REPO, "models_weights", "sound")
net = SmallCNN(); net.load_state_dict(torch.load(W + "/data_2s_mel40.pklmodel.pth", map_location="cpu")); net.eval(); cal = joblib.load(W + "/data_2s_mel40.pklcalib.pkl")
SR = 44100
def mel(y): return librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=40), ref=np.max).T
def score(ys):
    F = [mel(v) for v in ys]
    with torch.no_grad(): p = np.concatenate([torch.sigmoid(net(torch.tensor(np.stack(F[i:i + 64])[:, None], dtype=torch.float32))).numpy() for i in range(0, len(F), 64)])
    return p, cal.transform(p)
df = pd.read_csv(R + "/predictions_sequenced.csv")
def load(r):
    y, s = sf.read(f"{REPO}/captures/{r.folder}/audio_{r.id}.wav", dtype="float32"); assert s == SR, s
    return y if y.ndim == 1 else y.mean(1)
with ThreadPoolExecutor(8) as ex: Y = list(ex.map(load, df.itertuples()))
print("clip lengths", sorted(set(len(v) for v in Y)), flush=True)
p, c = score(Y); print("max diff to stored raw score", np.abs(p - df.p_raw_audio.values).max())
f = np.fft.rfftfreq(len(Y[0]), 1 / SR)
def stats(y):
    S = np.abs(np.fft.rfft(y)) ** 2; T = S.sum() + 1e-20
    return dict(rms_db=20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9), clip=float((np.abs(y) > .99).mean()), low=S[f < 200].sum() / T, mid=S[(f >= 200) & (f < 2000)].sum() / T, high=S[f >= 2000].sum() / T)
Q = pd.concat([df[["session", "folder", "y_true", "score_audio", "score_video"]], pd.DataFrame([stats(v) for v in Y])], axis=1)
Q["audio_pos"] = Q.score_audio > .5; Q["video_pos"] = Q.score_video > .5; Q["box"] = Q.score_video > 0
g = Q.groupby(["session", "folder"]).agg(n=("rms_db", "size"), rms=("rms_db", "median"), clip=("clip", "mean"), low=("low", "median"), mid=("mid", "median"), high=("high", "median"), audio=("audio_pos", "mean"), video=("video_pos", "mean"), box=("box", "mean")).round(3)
print(g.to_string()); g.to_csv(R + "/R2_transfer_audio_by_recording.csv")
rng = np.random.default_rng(5); n = len(Y[0]); rows = []
drone = np.where((df.y_true == 1) & (df.score_audio > .5))[0]
for s in ["2025-11-17 00_00", "2025-11-23 13_43"]:
    d = np.array([i for i in drone if df.session[i] == s]); q = np.where((df.session == s) & (df.folder == "no_drone") & (df.score_audio <= .5))[0]
    A = rng.choice(d, 100); Bk = rng.choice(q, 100)
    for fr in [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]:
        k = int(round(fr * n)); ys = [np.concatenate([Y[b][k:], Y[a][:k]]) for a, b in zip(A, Bk)]
        _, cc = score(ys); rows.append(dict(session=s, fraction=fr, seconds=2 * fr, detected=(cc > .5).mean(), median_conf=np.median(cc)))
O = pd.DataFrame(rows); O.round(4).to_csv(R + "/R2_audio_onset.csv", index=False); print(O.pivot(index="seconds", columns="session", values="detected").to_string())

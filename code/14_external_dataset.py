"""14_external_dataset.py - external test on the dataset of Svanstrom et al. (doi:10.1016/j.dib.2021.107521).

  python code/14_external_dataset.py --out results                      # from the stored detector scores
  python code/14_external_dataset.py --data <dataset>/Data --out results  # also re-runs both detectors

Audio and video are not synchronised in that dataset: pairs are class-matched and semi-synthetic.
Intervals: bootstrap over video clips.
"""
import argparse, glob, json, os, re, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from fz_worker import fz_many
EPS = 1e-6

def run_detectors(root, data, out):
    import cv2, joblib, librosa, torch, torch.nn as nn, torch.nn.init as init
    from ultralytics import YOLO
    nb = json.load(open(os.path.join(root, "multimodal_test.ipynb"), encoding="utf-8")); g = dict(nn=nn, init=init, torch=torch)
    exec("".join(nb["cells"][3]["source"]).split("# --- 1.2")[0], g)
    W = os.path.join(root, "models_weights"); net = g["SmallCNN"]()
    net.load_state_dict(torch.load(W + "/sound/data_2s_mel40.pklmodel.pth", map_location="cpu")); net.eval()
    cal = joblib.load(W + "/sound/data_2s_mel40.pklcalib.pkl"); yolo = YOLO(W + "/visual/yolo11n_640p_ncnn_model", task="detect"); V, A = [], []
    for v in sorted(glob.glob(data + "/Video_V/*.mp4")):
        cap = cv2.VideoCapture(v); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for k, fi in enumerate(np.linspace(0.1, 0.9, 5) * n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi)); ok, fr = cap.read()
            if ok: V.append(dict(clip=os.path.basename(v), cls=os.path.basename(v).split("_")[1], k=k, video_conf=max([float(b.conf[0]) for b in yolo(fr, verbose=False)[0].boxes if int(b.cls[0]) == 0], default=0.0)))
        cap.release()
    for a in sorted(glob.glob(data + "/Audio/*.wav")):
        y, sr = librosa.load(a, sr=44100)
        for k in range(len(y) // (2 * sr)):
            m = librosa.power_to_db(librosa.feature.melspectrogram(y=y[k * 2 * sr:(k + 1) * 2 * sr], sr=sr, n_mels=40), ref=np.max).T
            with torch.no_grad(): p = torch.sigmoid(net(torch.tensor(m[None, None], dtype=torch.float32))).item()
            A.append(dict(clip=os.path.basename(a), cls=re.sub(r"_\d+.*$", "", os.path.basename(a)).upper(), k=k, p_raw=p, audio_conf=float(cal.transform([p])[0])))
    pd.DataFrame(V).to_csv(out + "/ext_video_scores.csv", index=False); pd.DataFrame(A).to_csv(out + "/ext_audio_scores.csv", index=False)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", default=os.path.join(H, "..")); ap.add_argument("--data"); ap.add_argument("--out", default="results"); a = ap.parse_args()
    if a.data: run_detectors(a.repo, a.data, a.out)
    P = pd.read_csv(a.out + "/ext_video_scores.csv"); AR = pd.read_csv(a.out + "/ext_audio_scores.csv"); r = np.random.default_rng(3)
    P["drone"] = (P.cls == "DRONE").astype(int); AR["drone"] = (AR.cls == "DRONE").astype(int)
    print("video: AUC %.3f" % roc_auc_score(P.drone, P.video_conf)); print(P.groupby("cls").video_conf.apply(lambda s: (s > .5).mean()).round(3).to_string())
    print("audio: AUC %.3f" % roc_auc_score(AR.drone, AR.audio_conf)); print(AR.groupby("cls").audio_conf.apply(lambda s: (s > .5).mean()).round(3).to_string())
    amap = dict(DRONE="DRONE", HELICOPTER="HELICOPTER", BIRD="BACKGROUND", AIRPLANE="BACKGROUND"); pool = {c: AR[AR.cls == c].audio_conf.values for c in AR.cls.unique()}
    P["audio_conf"] = [pool[amap[c]][r.integers(len(pool[amap[c]]))] for c in P.cls]
    P["y_fz"] = np.concatenate(fz_many([(np.array([v]), np.array([u])) for v, u in zip(P.video_conf, P.audio_conf)]))
    y, v, u, z = P.drone.values, P.video_conf.values, P.audio_conf.values, P.y_fz.values
    dec = {"Video": v > .5, "Audio": u > .5, "Average": (v + u) / 2 > .5, "AND": (v > .5) & (u > .5), "OR": (v > .5) | (u > .5), "Fuzzy warning": z >= .5 - EPS, "Fuzzy alarm": z > .5 + EPS}
    ids = [np.where(P["clip"].values == c)[0] for c in np.unique(P["clip"].values)]
    q = np.random.default_rng(4); BI = [np.concatenate([ids[i] for i in q.integers(0, len(ids), len(ids))]) for _ in range(3000)]; rows = []
    for k, d in dec.items():
        ci = lambda c: np.percentile([d[ix][y[ix] == c].mean() for ix in BI], [2.5, 97.5]); rc, fc = ci(1), ci(0)
        rows.append(dict(config=k, recall=d[y == 1].mean(), recall_lo=rc[0], recall_hi=rc[1], FPR=d[y == 0].mean(), FPR_lo=fc[0], FPR_hi=fc[1]))
    E = pd.DataFrame(rows).round(3); print(E.to_string(index=False)); E.to_csv(a.out + "/ext_results.csv", index=False); P.to_csv(a.out + "/ext_semisynthetic_pairs.csv", index=False)

if __name__ == "__main__": main()

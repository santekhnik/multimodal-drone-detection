"""13_transfer_video.py <repo> <results> - image statistics of test recordings vs visual training set."""
import sys, os, glob, numpy as np, pandas as pd, cv2
from concurrent.futures import ThreadPoolExecutor
REPO, R = sys.argv[1:3]; cv2.setNumThreads(1)
def im(p):
    g = cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_2); h, w = g.shape; g = cv2.resize(g, (320, int(320 * h / w)), interpolation=cv2.INTER_AREA)
    return dict(w=2 * w, h=2 * h, bright=g.mean(), contrast=g.std(), sharp=cv2.Laplacian(g, cv2.CV_64F).var())
df = pd.read_csv(R + "/predictions_sequenced.csv"); T = sorted(glob.glob(REPO + "/training_datasets/visual/images/*"))
rng = np.random.default_rng(0); df = pd.concat([d.iloc[np.linspace(0, len(d) - 1, min(len(d), 40)).astype(int)] for _, d in df.groupby("seq")])
with ThreadPoolExecutor(12) as ex:
    A = pd.DataFrame(ex.map(im, [f"{REPO}/captures/{r.folder}/image_{r.id}.png" for r in df.itertuples()])); A["seq"] = df.seq.values
    B = pd.DataFrame(ex.map(im, T)); B["seq"] = "TRAIN"
D = pd.concat([A, B]); g = D.groupby("seq").agg(n=("w", "size"), w=("w", "median"), h=("h", "median"), bright=("bright", "median"), contrast=("contrast", "median"), sharp=("sharp", "median")).round(1); print(g.to_string()); g.to_csv(R + "/R2_transfer_video_by_recording.csv")
L = [list(map(float, l.split())) for p in glob.glob(REPO + "/training_datasets/visual/labels/*.txt") for l in open(p) if l.strip()]
L = np.array(L); s = np.sqrt(L[:, 3] * L[:, 4]); print("train boxes", len(L), "relative side sqrt(w*h) p10/50/90", np.percentile(s, [10, 50, 90]).round(4))

"""09_static_and_continuous.py - channel, fixed-rule and fuzzy results of the paper
(Table 7, the untuned rows of Table 8, Tables 10 and 11, Figs 11 and 12, video-calibration check).
Tuned baselines are in 11_grouped_baselines.py.

Usage (from the repository root)
  python code/09_static_and_continuous.py --predictions results/predictions_raw.csv --out results
  python code/09_static_and_continuous.py --repo . --out results      # also re-runs both detectors

The 1583 test pairs are consecutive cycles of 17 recordings. All intervals use a class-stratified
moving-block bootstrap (20-cycle blocks within recordings).
"""
import argparse, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusion_controller import AvailabilityAwareFusion

EPS = 1e-6          # y_crisp == 0.5 plateau tolerance
BLOCK = 20          # cycles per bootstrap block

# ----------------------------------------------------------------------------- inference
def run_inference(repo, out_csv):
    """Re-runs the evaluation notebook (cells 1,3,5,7,9,11) and stores per-pair scores."""
    nb = json.load(open(os.path.join(repo, "multimodal_test.ipynb"), encoding="utf-8"))
    g = {}
    src = lambda i: "".join(nb["cells"][i]["source"])
    exec(src(1), g); exec(src(3), g)
    cfg = src(5)
    for a, b in [('"yolo11n_640p_ncnn_model"', "models_weights/visual/yolo11n_640p_ncnn_model"),
                 ('"data_2s_mel40.pklmodel.pth"', "models_weights/sound/data_2s_mel40.pklmodel.pth"),
                 ('"data_2s_mel40.pklcalib.pkl"', "models_weights/sound/data_2s_mel40.pklcalib.pkl"),
                 ('"captures"', "captures")]:
        cfg = cfg.replace(a, repr(os.path.join(repo, b)))
    exec(cfg, g); exec(src(7), g); exec(src(9), g)
    loop = src(11).replace("is_drone_fuzzy = fuzzy_ctrl.is_drone_present(video_conf, audio_conf)",
                           "is_drone_fuzzy = fuzzy_ctrl.is_drone_present(video_conf, audio_conf); y_crisp = fuzzy_ctrl.feedback_value")
    loop = loop.replace('"score_audio": audio_conf', '"score_audio": audio_conf, "y_crisp": y_crisp, "id": unique_id, "p_raw_audio": p_raw')
    exec(loop, g)
    df = pd.DataFrame(g["results_data"]); df.to_csv(out_csv, index=False); return df

# ----------------------------------------------------------------------------- helpers
def prepare(df):
    df = df.copy()
    df["session"] = df["id"].astype(str).apply(lambda s: (re.search(r"(\d{4}-\d{2}-\d{2} \d{2}_\d{2})", s).group(1)
                                                         if re.search(r"\d{4}-\d{2}-\d{2}", s) else "no_ts"))
    df["idx"] = df["id"].astype(str).str.extract(r"^(\d+)")[0].astype(int)
    df["seq"] = df.session + "|" + df.folder
    return df.sort_values(["seq", "idx"]).reset_index(drop=True)

def blocks_of(df, y):
    seqs = df.seq.values; bl = []
    for s in np.unique(seqs):
        ix = np.where(seqs == s)[0]
        for b in range(0, len(ix), BLOCK): bl.append(ix[b:b + BLOCK])
    return [b for b in bl if y[b[0]] == 1], [b for b in bl if y[b[0]] == 0]

def mets(z, y, ix=None):
    yy = y if ix is None else y[ix]; q = z if ix is None else z[ix]
    tp = ((q == 1) & (yy == 1)).sum(); fp = ((q == 1) & (yy == 0)).sum()
    pr = tp / max(tp + fp, 1); rc = tp / (yy == 1).sum()
    return np.array([pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0, fp / (yy == 0).sum()])

def boot_indices(posb, negb, B, seed):
    r = np.random.default_rng(seed)
    return [np.concatenate([posb[i] for i in r.integers(0, len(posb), len(posb))] +
                           [negb[i] for i in r.integers(0, len(negb), len(negb))]) for _ in range(B)]

def ema(x, a):
    o = np.empty(len(x)); f = x[0]
    for i, v in enumerate(x):
        f = v if i == 0 else a * v + (1 - a) * f; o[i] = f
    return o

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="."); ap.add_argument("--predictions"); ap.add_argument("--out", default="results")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); O = lambda f: os.path.join(a.out, f)
    df = pd.read_csv(a.predictions) if a.predictions else run_inference(a.repo, O("predictions_raw.csv"))
    df = prepare(df); df.to_csv(O("predictions_sequenced.csv"), index=False)
    y = df.y_true.values.astype(int); pv = df.score_video.values; pa = df.score_audio.values; yc = df.y_crisp.values
    yF = df.y_pred_fuzzy.values.astype(int); seqs = df.seq.values
    posb, negb = blocks_of(df, y)
    print(f"{len(df)} pairs, {len(np.unique(seqs))} recordings, {len(posb)} drone / {len(negb)} no-drone blocks")

    # ---- static configurations (Tables 7 and 8)
    CFG = {"Video only": (pv > 0.5).astype(int), "Audio only": (pa > 0.5).astype(int),
           "Logical AND": ((pv > 0.5) & (pa > 0.5)).astype(int), "Logical OR": ((pv > 0.5) | (pa > 0.5)).astype(int),
           "Average (w=0.5, t=0.5)": ((0.5 * pv + 0.5 * pa) > 0.5).astype(int),
           "Fuzzy as evaluated (y>lambda)": yF, "Fuzzy warning (y>=lambda)": (yc >= 0.5 - EPS).astype(int),
           "Fuzzy alarm (y>lambda+0.01)": (yc > 0.5 + EPS).astype(int)}
    BI = boot_indices(posb, negb, 3000, 9); rows = []
    for k, z in CFG.items():
        pt = mets(z, y); bs = np.array([mets(z, y, ix) for ix in BI]); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        d = np.array([mets(z, y, ix) - mets(yF, y, ix) for ix in BI]); dlo, dhi = np.percentile(d, [2.5, 97.5], axis=0)
        r = dict(config=k, TP=int(((z == 1) & (y == 1)).sum()), FP=int(((z == 1) & (y == 0)).sum()))
        for j, m in enumerate(["precision", "recall", "F1", "FPR"]): r.update({m: pt[j], m + "_lo": lo[j], m + "_hi": hi[j]})
        r.update(d_recall_vs_fuzzy=pt[1] - mets(yF, y)[1], d_recall_lo=dlo[1], d_recall_hi=dhi[1],
                 d_FPR_vs_fuzzy=pt[3] - mets(yF, y)[3], d_FPR_lo=dlo[3], d_FPR_hi=dhi[3]); rows.append(r)
    T9 = pd.DataFrame(rows); T9.round(4).to_csv(O("table7_table8_static_block_ci.csv"), index=False)
    print(T9[["config", "TP", "FP", "precision", "recall", "FPR"]].round(3).to_string(index=False))

    # per-zone recall (block CI within zone)
    fol = df.folder.values; zr = []
    for name, z in [("video", CFG["Video only"]), ("audio", CFG["Audio only"]), ("fused", yF)]:
        for zn in ["1-2meters", "2-3meters", "3-5meters"]:
            bz = [b for b in posb if fol[b[0]] == zn]; r_ = np.random.default_rng(13)
            v = [z[np.concatenate([bz[i] for i in r_.integers(0, len(bz), len(bz))])].mean() for _ in range(3000)]
            zr.append(dict(system=name, zone=zn, recall=z[fol == zn].mean(), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
    pd.DataFrame(zr).round(4).to_csv(O("zone_recall_block_ci.csv"), index=False)

    # ---- continuous operation (Section 6.8)
    NC = AvailabilityAwareFusion()
    def nfz(V, A, alpha=None):
        NC.reset()
        if alpha is not None: V, A = ema(V, alpha), ema(A, alpha)
        return np.array([NC.threat(float(v), float(u)) for v, u in zip(V, A)])
    def per_seq(fn):
        out = np.empty(len(df))
        for s in np.unique(seqs):
            ix = np.where(seqs == s)[0]; out[ix] = fn(pv[ix], pa[ix])
        return out
    TEMP = {("fz", al): per_seq(lambda V, A: nfz(V, A, al)) for al in [None, 0.3, 0.5, 0.7]}
    for al in [0.3, 0.5, 0.7]: TEMP[("avg", al)] = per_seq(lambda V, A: ema(0.5 * V + 0.5 * A, al))
    CONT = {"Fuzzy, static (reset per pair), alarm": (yc > 0.5 + EPS).astype(int),
            "Fuzzy with state, alarm": (TEMP[("fz", None)] > 0.5 + EPS).astype(int),
            "Fuzzy with state, EMA 0.3, alarm": (TEMP[("fz", 0.3)] > 0.5 + EPS).astype(int),
            "Fuzzy with state, EMA 0.5, alarm": (TEMP[("fz", 0.5)] > 0.5 + EPS).astype(int),
            "Average, static": ((0.5 * pv + 0.5 * pa) > 0.5).astype(int),
            "Average + EMA 0.3": (TEMP[("avg", 0.3)] > 0.5).astype(int), "Average + EMA 0.5": (TEMP[("avg", 0.5)] > 0.5).astype(int)}
    rows = []
    for k, z in CONT.items():
        pt = mets(z, y); bs = np.array([mets(z, y, ix) for ix in BI]); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(config=k, precision=pt[0], recall=pt[1], recall_lo=lo[1], recall_hi=hi[1], FPR=pt[3], FPR_lo=lo[3], FPR_hi=hi[3]))
    pd.DataFrame(rows).round(4).to_csv(O("continuous_operation_block_ci.csv"), index=False)
    print(pd.DataFrame(rows)[["config", "recall", "FPR"]].round(3).to_string(index=False))
    auc = {"fuzzy static": roc_auc_score(y, yc), "fuzzy with state": roc_auc_score(y, TEMP[("fz", None)]),
           "fuzzy with state EMA 0.5": roc_auc_score(y, TEMP[("fz", 0.5)]), "average": roc_auc_score(y, 0.5 * pv + 0.5 * pa),
           "average EMA 0.5": roc_auc_score(y, TEMP[("avg", 0.5)])}
    json.dump({k: round(v, 4) for k, v in auc.items()}, open(O("auc.json"), "w"), indent=1)

    # significance of key differences (block bootstrap, 4000 resamples)
    BI2 = boot_indices(posb, negb, 4000, 2)
    A_ = CONT["Average, static"]; Ad = CFG["Audio only"]; Vd = CFG["Video only"]
    Fs = CONT["Fuzzy, static (reset per pair), alarm"]; Ft = CONT["Fuzzy with state, alarm"]; Ft3 = CONT["Fuzzy with state, EMA 0.3, alarm"]
    rec = lambda z, ix: z[ix][y[ix] == 1].mean(); fpr = lambda z, ix: z[ix][y[ix] == 0].mean()
    prec = lambda z, ix: z[ix][y[ix] == 1].sum() / max(z[ix].sum(), 1)
    tests = {"FPR audio - fused static alarm": lambda ix: fpr(Ad, ix) - fpr(Fs, ix),
             "FPR audio - fused with state": lambda ix: fpr(Ad, ix) - fpr(Ft, ix),
             "FPR audio - fused with state EMA0.3": lambda ix: fpr(Ad, ix) - fpr(Ft3, ix),
             "FPR video - fused static alarm": lambda ix: fpr(Vd, ix) - fpr(Fs, ix),
             "Recall fused with state - fused static": lambda ix: rec(Ft, ix) - rec(Fs, ix),
             "Recall fused with state - video": lambda ix: rec(Ft, ix) - rec(Vd, ix),
             "Precision fused with state EMA0.3 - audio": lambda ix: prec(Ft3, ix) - prec(Ad, ix)}
    sig = []
    for k, fn in tests.items():
        v = np.array([fn(ix) for ix in BI2]); lo, md, hi = np.percentile(v, [2.5, 50, 97.5])
        sig.append(dict(comparison=k, estimate=md, ci_lo=lo, ci_hi=hi, significant=bool(lo > 0 or hi < 0)))
    def recall_at_fpr(s, f, ix=None):
        yy = y if ix is None else y[ix]; ss = s if ix is None else s[ix]
        neg = np.sort(ss[yy == 0])[::-1]; thr = neg[int(np.floor(f * len(neg)))]; return (ss[yy == 1] > thr).mean()
    for f in [0.06, 0.087]:
        for a_, b_ in [(("fz", None), ("avg", 0.5)), (("fz", 0.5), ("avg", 0.5))]:
            v = np.array([recall_at_fpr(TEMP[a_], f, ix) - recall_at_fpr(TEMP[b_], f, ix) for ix in BI2[:2000]])
            lo, md, hi = np.percentile(v, [2.5, 50, 97.5])
            sig.append(dict(comparison=f"Recall at FPR {f}: {a_} - {b_}", estimate=md, ci_lo=lo, ci_hi=hi, significant=bool(lo > 0 or hi < 0)))
    pd.DataFrame(sig).round(4).to_csv(O("significance_block_bootstrap.csv"), index=False)

    # ---- approach-and-departure episodes (Table 11)
    full = [s for s in sorted(df.session.unique()) if all((df.session == s).sum() and ((df.session == s) & (df.folder == f)).any()
                                                         for f in ["no_drone", "3-5meters", "2-3meters", "1-2meters"])]
    segs = {(s, f): np.where(seqs == f"{s}|{f}")[0] for s in full for f in ["no_drone", "3-5meters", "2-3meters", "1-2meters"]}
    rE = np.random.default_rng(21)
    def take(ix, n):
        st = rE.integers(0, max(1, len(ix) - n)); return ix[st:st + n]
    eps_ = []
    for e in range(120):
        s = full[e % len(full)]; nd = segs[(s, "no_drone")]; pre = take(nd, 15); post = take(nd, 15)
        body = [take(segs[(s, z)], 10) for z in ["3-5meters", "2-3meters", "1-2meters"]]
        ix = np.concatenate([pre] + body + [post]); lab = np.r_[np.zeros(len(pre)), np.ones(sum(len(b) for b in body)), np.zeros(len(post))]
        eps_.append((s, ix, lab))
    METH = {"Fuzzy+state": lambda V, A: nfz(V, A) > 0.5 + EPS, "Fuzzy+state, EMA 0.3": lambda V, A: nfz(V, A, 0.3) > 0.5 + EPS,
            "Average+EMA 0.3": lambda V, A: ema(0.5 * V + 0.5 * A, 0.3) > 0.5, "Average+EMA 0.5": lambda V, A: ema(0.5 * V + 0.5 * A, 0.5) > 0.5,
            "Average, no smoothing": lambda V, A: (0.5 * V + 0.5 * A) > 0.5}
    R = []
    for k, (s, ix, lab) in enumerate(eps_):
        V, A = pv[ix], pa[ix]; on = int(np.argmax(lab)); off = int(len(lab) - np.argmax(lab[::-1]))
        for m, fn in METH.items():
            z = fn(V, A).astype(int); d = z[on:off]; after = z[off:]
            tclr = int(np.argmax(after == 0)) if (after == 0).any() else len(after)
            R.append(dict(ep=k, session=s, method=m, detected=int(d.any()), cycles_to_alarm=int(np.argmax(d)) + 1 if d.any() else np.nan,
                          frac_alarm_during_drone=d.mean(), cycles_to_clear=tclr, false_alarm_before=int(z[:on].any()),
                          det_by_zone_35=int(z[on:on + 10].any())))
    R = pd.DataFrame(R); R.to_csv(O("approach_episodes.csv"), index=False)
    summ = R.groupby("method").agg(detected=("detected", "mean"), cycles_to_alarm=("cycles_to_alarm", "median"), alarm_in_3_5m=("det_by_zone_35", "mean"),
                                   alarm_fraction=("frac_alarm_during_drone", "mean"), FA_before=("false_alarm_before", "mean"), cycles_to_clear=("cycles_to_clear", "median"))
    summ.round(3).to_csv(O("table11_approach_summary.csv")); print(summ.round(3).to_string())

    # ---- prevalence, paired block resampling (Table 10, Fig. 12)
    DEC = {"Fused": yF, "Video": CFG["Video only"], "Audio": CFG["Audio only"]}; rp = np.random.default_rng(17); NN = 2000
    def draw(bl, n):
        out, tot = [], 0
        while tot < n:
            b = bl[rp.integers(len(bl))]; out.append(b); tot += len(b)
        return np.concatenate(out)[:n]
    rows, best = [], []
    for pi in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
        npos = max(1, round(pi * NN)); M = {k: {m: [] for m in ["PPV", "MCC", "err"]} for k in DEC}
        for _ in range(3000):
            ix = np.r_[draw(posb, npos), draw(negb, NN - npos)]; yy = y[ix]
            for k, z in DEC.items():
                q = z[ix]; tp = float(((q == 1) & (yy == 1)).sum()); fp = float(((q == 1) & (yy == 0)).sum())
                fn_ = float(((q == 0) & (yy == 1)).sum()); tn = float(((q == 0) & (yy == 0)).sum()); den = (tp + fp) * (tp + fn_) * (tn + fp) * (tn + fn_)
                M[k]["PPV"].append(tp / max(tp + fp, 1)); M[k]["err"].append((fp + fn_) / NN); M[k]["MCC"].append((tp * tn - fp * fn_) / np.sqrt(den) if den > 0 else 0.0)
        for k in DEC:
            r = {"prevalence": pi, "system": k}
            for m in M[k]:
                lo, md, hi = np.percentile(M[k][m], [2.5, 50, 97.5]); r.update({m + "_median": md, m + "_lo": lo, m + "_hi": hi})
            rows.append(r)
        b = {"prevalence": pi}
        for m in ["PPV", "MCC", "err"]:
            f, au, vi = [np.array(M[k][m]) for k in ["Fused", "Audio", "Video"]]
            b[m] = np.mean((f < au) & (f < vi)) if m == "err" else np.mean((f > au) & (f > vi))
            b[m + "_vs_audio"] = np.mean(f < au) if m == "err" else np.mean(f > au)
        best.append(b)
    PT = pd.DataFrame(rows); PT.round(4).to_csv(O("prevalence_block_resampling.csv"), index=False)
    pd.DataFrame(best).round(3).to_csv(O("prevalence_block_P_fused_best.csv"), index=False)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6)); col = {"Video": "tab:blue", "Audio": "tab:orange", "Fused": "tab:red"}
    for j, (k, lab) in enumerate([("PPV", "Precision (PPV)"), ("MCC", "MCC"), ("err", "Error rate (equal costs)")]):
        for s in col:
            x = PT[PT.system == s]; ax[j].plot(x.prevalence, x[k + "_median"], color=col[s], label=s, marker="o", ms=3)
            ax[j].fill_between(x.prevalence, x[k + "_lo"], x[k + "_hi"], color=col[s], alpha=.13)
        ax[j].set_xscale("log"); ax[j].set_xlabel("Drone prevalence π"); ax[j].set_ylabel(lab)
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(O("fig12_prevalence.png"), dpi=300)

    # ---- Fig. 11
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
    S_ = {"Video (YOLO conf)": pv, "Audio (calibrated CNN)": pa, "Average (w = 0.5)": 0.5 * pv + 0.5 * pa,
          "Fuzzy controller, static": yc, "Fuzzy controller with state": TEMP[("fz", None)]}
    for (n, s), c in zip(S_.items(), ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]):
        f, t, _ = roc_curve(y, s); ax[0].plot(f, t, c=c, label="%s (AUC %.3f)" % (n, roc_auc_score(y, s)))
        p_, r_, _ = precision_recall_curve(y, s); ax[1].plot(r_, p_, c=c, label="%s (AP %.3f)" % (n, average_precision_score(y, s)))
    ax[0].plot([0, 1], [0, 1], "k:", lw=.7); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[0].legend(fontsize=7, loc="lower right"); ax[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(O("fig11_roc_pr.png"), dpi=300)

    # ---- video calibration check (cross-fitted box-only isotonic; Section 6.5)
    out = []
    for tag, grp in [("leave-one-session-out", df.session.values)]:
        V = np.zeros(len(df)); box = pv > 0
        for g_ in np.unique(grp):
            te = (grp == g_) & box; tr = (grp != g_) & box
            if te.sum(): V[te] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(pv[tr], y[tr]).predict(pv[te])
        ycv = np.array([(NC.reset(), NC.threat(float(v), float(u)))[1] for v, u in zip(V, pa)])
        for k, z in {"Average": ((0.5 * V + 0.5 * pa) > 0.5).astype(int), "Fuzzy warning": (ycv >= 0.5 - EPS).astype(int),
                     "Fuzzy alarm": (ycv > 0.5 + EPS).astype(int)}.items():
            m_ = mets(z, y); out.append(dict(calibration=tag, config=k, precision=m_[0], recall=m_[1], FPR=m_[3]))
    pd.DataFrame(out).round(4).to_csv(O("video_calibration_check.csv"), index=False)
    print("done ->", a.out)

if __name__ == "__main__":
    main()

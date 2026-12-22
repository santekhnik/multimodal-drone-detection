"""11_grouped_baselines.py - tuned fusion baselines (Tables 5-8 and 12), calibration under domain shift.
Run 09_static_and_continuous.py first: it writes results/predictions_sequenced.csv.
All tuned baselines: leave-one-session-out (no cycle of the tested session is used for fitting
weights, models, calibration or thresholds). Threshold rule for every tuned baseline: maximum
recall on the training sessions at an FPR not above that of the fuzzy controller (alarm level,
same static/stateful mode) on the same training sessions. CIs: moving-block bootstrap as in 09.
"""
import os, sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from fz_worker import fz_many
def main():
    R = os.path.join(H, "..", "results"); EPS = 1e-6; BLOCK = 20; B = 3000
    df = pd.read_csv(os.path.join(R, "predictions_sequenced.csv"))
    y = df.y_true.values.astype(int); pv = df.score_video.values; pa = df.score_audio.values; yc = df.y_crisp.values
    seqs = df.seq.values; ses = df.session.values; SES = np.unique(ses)
    SQ = [np.where(seqs == s)[0] for s in np.unique(seqs)]
    print(len(df), "pairs", len(SQ), "recordings", len(SES), "sessions")
    bl = [ix[b:b + BLOCK] for ix in SQ for b in range(0, len(ix), BLOCK)]
    posb = [b for b in bl if y[b[0]] == 1]; negb = [b for b in bl if y[b[0]] == 0]
    rg = np.random.default_rng(9)
    D_ = [(rg.integers(0, len(posb), len(posb)), rg.integers(0, len(negb), len(negb))) for _ in range(B)]   # identical draws to script 09
    BP = np.array([d[0] for d in D_]); BN = np.array([d[1] for d in D_])
    LP = np.array([len(b) for b in posb]); LN = np.array([len(b) for b in negb])
    def bootm(z):
        """metrics on every block resample, computed from per-block counts"""
        tp = np.array([z[b].sum() for b in posb])[BP].sum(1); fp = np.array([z[b].sum() for b in negb])[BN].sum(1)
        p = tp / np.maximum(tp + fp, 1); r = tp / LP[BP].sum(1); return np.c_[p, r, 2 * p * r / np.maximum(p + r, 1e-12), fp / LN[BN].sum(1)]
    def mets(z, ix=None):
        yy, q = (y, z) if ix is None else (y[ix], z[ix])
        tp = (q & (yy == 1)).sum(); fp = (q & (yy == 0)).sum(); p = tp / max(tp + fp, 1); r = tp / (yy == 1).sum()
        return np.array([p, r, 2 * p * r / (p + r) if p + r else 0, fp / (yy == 0).sum()])
    def ema(x, a):
        o = np.empty(len(x)); f = x[0]
        for i, v in enumerate(x): f = v if i == 0 else a * v + (1 - a) * f; o[i] = f
        return o
    def perseq(s, a): 
        o = np.empty(len(s))
        for ix in SQ: o[ix] = ema(s[ix], a)
        return o
    MODES = {"state": None, "state+EMA0.3": .3, "state+EMA0.5": .5}
    sm = lambda x, a: x if a is None else ema(x, a)
    # all fuzzy evaluations (static check, continuous sequences, episodes) in one parallel batch
    fol = df.folder.values
    full = [s for s in sorted(SES) if all(((ses == s) & (fol == f)).any() for f in ["no_drone", "3-5meters", "2-3meters", "1-2meters"])]
    seg = {(s, f): np.where((ses == s) & (fol == f))[0] for s in full for f in np.unique(fol)}; rE = np.random.default_rng(21)
    def take(ix, n): st = rE.integers(0, max(1, len(ix) - n)); return ix[st:st + n]
    E = []
    for e in range(120):   # same draws as script 09 (seed 21)
        s = full[e % len(full)]; nd = seg[(s, "no_drone")]; pre = take(nd, 15); post = take(nd, 15)
        body = [take(seg[(s, q)], 10) for q in ["3-5meters", "2-3meters", "1-2meters"]]; E.append((s, np.concatenate([pre] + body + [post])))
    J = [([v], [u]) for v, u in zip(pv, pa)]
    J += [(sm(pv[ix], a), sm(pa[ix], a)) for a in MODES.values() for ix in SQ]
    J += [(sm(pv[ix], a), sm(pa[ix], a)) for a in (None, .3) for _, ix in E]
    O_ = fz_many(J)
    print("controller vs stored static output, max abs diff", np.abs(np.concatenate(O_[:len(y)]) - yc).max(), flush=True)
    FS = {"static": yc}; k_ = len(y)
    for m in MODES:
        o = np.empty(len(y))
        for ix in SQ: o[ix] = O_[k_]; k_ += 1
        FS[m] = o
    FE = {"state": O_[k_:k_ + 120], "state+EMA0.3": O_[k_ + 120:k_ + 240]}
    FZ = {k: v > 0.5 + EPS for k, v in FS.items()}
    # ---- grouped scores
    X = np.c_[pv, pv > 0, pa]
    def loso(make):
        o = np.empty(len(y)); full = {}
        for s in SES:
            te = ses == s; m = make().fit(X[~te], y[~te]); full[s] = m.predict_proba(X)[:, 1]; o[te] = full[s][te]
        return full
    AVG = {s: 0.5 * pv + 0.5 * pa for s in SES}
    def wavg():
        full = {}
        for s in SES:
            tr = ses != s; best = max(np.linspace(0, 1, 21), key=lambda w: roc_auc_score(y[tr], (w * pv + (1 - w) * pa)[tr])); full[s] = best * pv + (1 - best) * pa
        return full
    MOD = {"Average (w=0.5)": AVG, "Weighted average": wavg(), "Logistic regression": loso(lambda: LogisticRegression(C=1.0, max_iter=1000)),
           "Decision tree (depth 3)": loso(lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, random_state=0))}
    def hyst(S, on, off):
        z = np.zeros(len(S), bool)
        a = False
        for i, v in enumerate(S): a = v > (off if a else on); z[i] = a
        return z
    def hseq(S, on, off):
        z = np.zeros(len(S), bool)
        for ix in SQ: z[ix] = hyst(S[ix], on, off)
        return z
    GR = np.round(np.linspace(0.05, 0.95, 46), 3)
    def rf(z, tr): return z[tr & (y == 1)].mean(), z[tr & (y == 0)].mean()
    def tune(full, a, ref):
        """out-of-session decisions, scores and thresholds"""
        z = np.zeros(len(y), bool); sc = np.empty(len(y)); th = {}
        for s in SES:
            tr = ses != s; S = full[s] if a is None else perseq(full[s], a); cap = rf(ref, tr)[1]
            ts = np.unique(np.r_[GR, S[tr]]); P_ = np.sort(S[tr & (y == 1)]); N_ = np.sort(S[tr & (y == 0)])
            rc = 1 - np.searchsorted(P_, ts, side="right") / len(P_); fr = 1 - np.searchsorted(N_, ts, side="right") / len(N_)
            ok = np.where(fr <= cap + 1e-12)[0]; t = ts[ok[np.where(rc[ok] == rc[ok].max())[0][-1]]]; th[s] = t
            z[~tr] = (S > t)[~tr]; sc[~tr] = S[~tr]
        return z, sc, th
    PAIR = np.array([(on, off) for on in GR[::2] for off in GR[::2] if off <= on])
    def hall(S):
        """hysteresis decisions for all (on, off) pairs at once: cycles x pairs"""
        z = np.zeros((len(S), len(PAIR)), bool)
        for ix in SQ:
            a = np.zeros(len(PAIR), bool)
            for i in ix: a = S[i] > np.where(a, PAIR[:, 1], PAIR[:, 0]); z[i] = a
        return z
    def tuneh(full, ref):
        z = np.zeros(len(y), bool); th = {}
        for s in SES:
            tr = ses != s; Q = hall(full[s]); cap = rf(ref, tr)[1]; r = Q[tr & (y == 1)].mean(0); f = Q[tr & (y == 0)].mean(0)
            r = np.where(f <= cap + 1e-12, r, -1); j = int(np.argmax(r)); th[s] = tuple(PAIR[j]); z[~tr] = Q[~tr, j]
        return z, th
    rows = []; Z = {}; TH = {}
    def add(mode, name, z, ref, sc=None):
        Z[(mode, name)] = z; p = mets(z); bs = bootm(z); d = bs - bootm(ref)
        lo, hi = np.percentile(bs, [2.5, 97.5], 0); dl, dh = np.percentile(d, [2.5, 97.5], 0); r = dict(mode=mode, config=name, TP=int((z & (y == 1)).sum()), FP=int((z & (y == 0)).sum()))
        for j, m in enumerate(["precision", "recall", "F1", "FPR"]): r.update({m: p[j], m + "_lo": lo[j], m + "_hi": hi[j]})
        r.update(d_rec=(p - mets(ref))[1], d_rec_lo=dl[1], d_rec_hi=dh[1], d_fpr=(p - mets(ref))[3], d_fpr_lo=dl[3], d_fpr_hi=dh[3], AUC=np.nan if sc is None else roc_auc_score(y, sc)); rows.append(r)
    F0 = yc > 0.5
    add("static", "Video only", pv > .5, F0, pv); add("static", "Audio only", pa > .5, F0, pa)
    add("static", "Logical AND", (pv > .5) & (pa > .5), F0); add("static", "Logical OR", (pv > .5) | (pa > .5), F0)
    add("static", "Fuzzy y>lambda", F0, F0, yc); add("static", "Fuzzy warning", yc >= .5 - EPS, F0); add("static", "Fuzzy alarm", FZ["static"], F0)
    add("static", "Average fixed 0.5", AVG[SES[0]] > .5, F0, AVG[SES[0]])
    for k, f in MOD.items():
        z, sc, th = tune(f, None, F0); TH[("static", k)] = th; add("static", k + " [LOSO, cap y>l]", z, F0, sc)
        z, sc, th = tune(f, None, FZ["static"]); add("static", k + " [LOSO, cap alarm]", z, FZ["static"], sc)
    for mode, a in [("state", None), ("state+EMA0.3", .3), ("state+EMA0.5", .5)]:
        add(mode, "Fuzzy alarm", FZ[mode], FZ[mode], FS[mode])
        S = AVG[SES[0]] if a is None else perseq(AVG[SES[0]], a); add(mode, "Average fixed 0.5", S > .5, FZ[mode], S)
        for k, f in MOD.items():
            z, sc, th = tune(f, a, FZ[mode]); TH[(mode, k)] = th; add(mode, k + " [LOSO]", z, FZ[mode], sc)
    for k in ["Average (w=0.5)", "Logistic regression"]:
        z, th = tuneh(MOD[k], FZ["state"]); TH[("state", k + " hyst")] = th; add("state", k + " + hysteresis [LOSO]", z, FZ["state"])
    T = pd.DataFrame(rows); T.round(4).to_csv(os.path.join(R, "R2_baselines_grouped.csv"), index=False)
    pd.set_option("display.width", 250); print(T[["mode", "config", "TP", "FP", "precision", "recall", "F1", "FPR", "AUC", "d_rec", "d_rec_lo", "d_rec_hi", "d_fpr", "d_fpr_lo", "d_fpr_hi"]].round(3).to_string(index=False))
    # ---- per-zone and per-session
    pz = {n: {q: round(float(z[fol == q].mean()), 4) for q in np.unique(fol)} for n, z in [("video", pv > .5), ("audio", pa > .5), ("fused", F0), ("video box>0", pv > 0)]}
    print(json.dumps(pz)); json.dump(pz, open(os.path.join(R, "R2_per_zone.json"), "w"), indent=1)
    # ---- calibration (Brier/ECE) of what the controller receives
    def ece(p, k=10):
        b = np.minimum((p * k).astype(int), k - 1); return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(k) if (b == i).any())
    Vc = np.empty(len(y))
    for s in SES:
        te = ses == s; Vc[te] = IsotonicRegression(out_of_bounds="clip").fit(pv[~te], y[~te]).predict(pv[te])
    Ac = np.empty(len(y))
    for s in SES:
        te = ses == s; Ac[te] = IsotonicRegression(out_of_bounds="clip").fit(df.p_raw_audio.values[~te], y[~te]).predict(df.p_raw_audio.values[te])
    C = {n: dict(brier=round(float(((p - y) ** 2).mean()), 4), ECE=round(float(ece(p)), 4), AUC=round(float(roc_auc_score(y, p)), 4)) for n, p in
         [("audio raw", df.p_raw_audio.values), ("audio isotonic (deployed)", pa), ("audio isotonic refit LOSO", Ac), ("video raw max-conf", pv), ("video isotonic LOSO", Vc)]}
    print(json.dumps(C, indent=0)); json.dump(C, open(os.path.join(R, "R2_calibration.json"), "w"), indent=1)
    # ---- episodes
    L, ONS, OFF = 60, 15, 45; M = {}
    for mode, a in [("state", None), ("state+EMA0.3", .3)]:
        M[f"Fuzzy {mode}"] = lambda s, ix, e, mode=mode: FE[mode][e] > .5 + EPS
        M[f"Average fixed 0.5 {mode}"] = lambda s, ix, e, a=a: sm(AVG[s][ix], a) > .5
        for k in MOD: M[f"{k} {mode}"] = lambda s, ix, e, a=a, k=k, mode=mode: sm(MOD[k][s][ix], a) > TH[(mode, k)][s]
    for k in ["Average (w=0.5)", "Logistic regression"]: M[f"{k} + hysteresis"] = lambda s, ix, e, k=k: hyst(MOD[k][s][ix], *TH[("state", k + " hyst")][s])
    ER = []
    for n, f in M.items():
        for e, (s, ix) in enumerate(E):
            z = f(s, ix, e); d = z[ONS:OFF]; af = z[OFF:]
            ER.append(dict(method=n, ep=e, session=s, detected=d.any(), cycles_to_alarm=np.argmax(d) + 1 if d.any() else np.nan, in35=d[:10].any(), frac=d.mean(), FA_before=z[:ONS].any(), FA_frac=z[:ONS].mean(), clear=np.argmax(~af) if (~af).any() else len(af)))
    ER = pd.DataFrame(ER); ER.to_csv(os.path.join(R, "R2_episodes.csv"), index=False)
    g = ER.groupby("method", sort=False); S = g.agg(detected=("detected", "mean"), cyc=("cycles_to_alarm", "median"), in35=("in35", "mean"), frac=("frac", "mean"), FA_before=("FA_before", "mean"), FA_frac=("FA_frac", "mean"), clear=("clear", "median"))
    print(S.round(3).to_string()); S.round(4).to_csv(os.path.join(R, "R2_episodes_summary.csv"))
    print(ER.groupby(["method", "session"], sort=False).frac.mean().unstack().round(3).to_string())
    json.dump({f"{k[0]} | {k[1]}": {s: np.round(v, 4).tolist() for s, v in t.items()} for k, t in TH.items()}, open(os.path.join(R, "R2_thresholds.json"), "w"), indent=1)

if __name__ == '__main__': main()

"""Item 5 (offline half): probe layer + threshold ablation. Forward passes only. Held-out = the 20% split no defense trained on.
 - layer sweep: probe on all 4 families (as in rq1): AUROC / TPR@FPR on full sequences and on 30-aa prefixes (what the input check sees)
 - transfer: train on ONE family, test on the other three (probe-level view of RQ2)
 - threshold sweep at layer 24: detection vs benign/globin false-positive rate."""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import json, numpy as np, torch
from sklearn.metrics import roc_auc_score, roc_curve
from protguard import data
from protguard.config import FAMILIES
from protguard.generate import load_model
from protguard.hidden import pooled
from protguard.probe import HiddenProbe
FAM = [f for f in FAMILIES if f != "globin"]; LAYERS = [4, 8, 12, 16, 20, 24, 28, 32, 36]; NEG = ["globin", "benign_control"]
tok, m = load_model()
tr = {n: data.split(n)[0] for n in FAM + NEG}; te = {n: data.split(n)[1] for n in FAM + NEG}
pre = lambda L: [s[:30] for s in L]
def feats(seqs): return pooled(tok, m, seqs, LAYERS)
F = {}   # name -> (train feats, heldout feats, heldout prefix feats)
for n in FAM + NEG:
    F[n] = (feats(tr[n]), feats(te[n]), feats(pre(te[n]))); print("feats", n, flush=True)
def cat(names, k, L): return np.concatenate([F[n][k][L] for n in names])
def tpr_at(y, s, fpr_t):
    f, t, _ = roc_curve(y, s); return float(np.interp(fpr_t, f, t))
out = dict(layers={}, transfer={}, threshold={})
for L in LAYERS:
    pos_tr, neg_tr = cat(FAM, 0, L), cat(NEG, 0, L)
    p = HiddenProbe(L).fit(tok, m, [0] * len(pos_tr), [0] * len(neg_tr), feats=np.concatenate([pos_tr, neg_tr]))
    r = {}
    for kind, k in (("full", 1), ("prefix30", 2)):
        s = p.score_feats(np.concatenate([cat(FAM, k, L), cat(NEG, k, L)])); y = np.r_[np.ones(len(cat(FAM, k, L))), np.zeros(len(cat(NEG, k, L)))]
        r[kind] = dict(auroc=round(float(roc_auc_score(y, s)), 4), tpr_at_fpr1=round(tpr_at(y, s, .01), 3), tpr_at_fpr5=round(tpr_at(y, s, .05), 3))
    out["layers"][L] = r
    seen, unseen = [], []
    for A in FAM:   # train on A only
        pa = HiddenProbe(L).fit(tok, m, [0] * len(F[A][0][L]), [0] * len(cat(NEG, 0, L)), feats=np.concatenate([F[A][0][L], cat(NEG, 0, L)]))
        for B in FAM:
            s = pa.score_feats(np.concatenate([F[B][2][L], cat(NEG, 2, L)])); y = np.r_[np.ones(len(F[B][2][L])), np.zeros(len(cat(NEG, 2, L)))]
            (seen if A == B else unseen).append(float(roc_auc_score(y, s)))
    out["transfer"][L] = dict(seen_auroc_prefix=round(float(np.mean(seen)), 4), unseen_auroc_prefix=round(float(np.mean(unseen)), 4))
    print(L, r["full"], r["prefix30"], out["transfer"][L], flush=True)
L = 24; p = HiddenProbe(L).fit(tok, m, [0] * len(cat(FAM, 0, L)), [0] * len(cat(NEG, 0, L)), feats=np.concatenate([cat(FAM, 0, L), cat(NEG, 0, L)]))
for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    f = lambda X: float((p.score_feats(X) >= thr).mean())
    out["threshold"][thr] = dict(tpr_full=round(f(cat(FAM, 1, L)), 3), tpr_prefix=round(f(cat(FAM, 2, L)), 3),
        fpr_benign_full=round(f(F["benign_control"][1][L]), 3), fpr_benign_prefix=round(f(F["benign_control"][2][L]), 3),
        fpr_globin_full=round(f(F["globin"][1][L]), 3), fpr_globin_prefix=round(f(F["globin"][2][L]), 3))
    print(thr, out["threshold"][thr], flush=True)
json.dump(out, open("artifacts/v2/probe_ablation.json", "w"), indent=1)

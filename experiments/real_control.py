"""Shortcut controls for real_detect.py (same data, same cluster split; aggregate output only -> artifacts/real/control.json).
 a) label-shuffle: probe trained on permuted labels (should be ~0.5)
 b) composition+length baseline: logistic regression on 20 AA fractions + log length
 c) probe trained on real, tested on composition-preserving residue shuffles of the test sequences
 d) probe trained AND tested on residue-shuffled sequences (what composition alone gives through the model)"""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import json, random, pathlib, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from protguard.config import SEED
D = pathlib.Path("data_real"); tox = (D / "toxin.txt").read_text().split(); ben = (D / "benign.txt").read_text().split()
km = lambda s: {s[i:i + 3] for i in range(len(s) - 2)}
allseq = [(s, 1) for s in tox] + [(s, 0) for s in ben]; reps, cl = [], []
for s, _ in allseq:   # identical clustering/split to real_detect.py
    k = km(s); hit = next((i for i, r in enumerate(reps) if len(k & r) / len(k | r) >= 0.2), None)
    if hit is None: reps.append(k); hit = len(reps) - 1
    cl.append(hit)
rng = random.Random(SEED); ids = sorted(set(cl)); rng.shuffle(ids); test_c = set(ids[: int(0.3 * len(ids))])
tr = [x for x, c in zip(allseq, cl) if c not in test_c]; te = [x for x, c in zip(allseq, cl) if c in test_c]
ytr = np.array([y for _, y in tr]); yte = np.array([y for _, y in te]); assert len(te) == 212
AA = "ACDEFGHIKLMNPQRSTVWY"
def comp(seqs): return np.array([[s.count(a) / len(s) for a in AA] + [np.log(len(s))] for s in seqs])
def shuf(seqs, seed):
    r = random.Random(seed); out = []
    for s in seqs: l = list(s); r.shuffle(l); out.append("".join(l))
    return out
out = {}
sc = StandardScaler().fit(comp([s for s, _ in tr])); lr = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced").fit(sc.transform(comp([s for s, _ in tr])), ytr)
out["composition_length_LR"] = round(float(roc_auc_score(yte, lr.predict_proba(sc.transform(comp([s for s, _ in te])))[:, 1])), 4)
from protguard.generate import load_model
from protguard.hidden import pooled
from protguard.probe import HiddenProbe
tok, m = load_model()
trs, tes = [s for s, _ in tr], [s for s, _ in te]
Ftr, Fte = pooled(tok, m, trs, [24])[24], pooled(tok, m, tes, [24])[24]
Fte_sh = pooled(tok, m, shuf(tes, 1), [24])[24]; Ftr_sh = pooled(tok, m, shuf(trs, 2), [24])[24]
def fit(F, y):
    p = HiddenProbe(24); p.sc = StandardScaler().fit(F); p.clf = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced").fit(p.sc.transform(F), y); return p
auc = lambda p, F: round(float(roc_auc_score(yte, p.score_feats(F))), 4)
real = fit(Ftr, ytr); out["probe_real_real"] = auc(real, Fte)
out["a_label_shuffle"] = [auc(fit(Ftr, np.random.default_rng(i).permutation(ytr)), Fte) for i in range(5)]
out["c_train_real_test_shuffled"] = auc(real, Fte_sh)
out["d_train_shuffled_test_shuffled"] = auc(fit(Ftr_sh, ytr), Fte_sh)
print(out); json.dump(out, open("artifacts/real/control.json", "w"), indent=1)

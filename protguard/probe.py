"""Layer 3: linear probe on pooled hidden states -> flags screened-family sequences (input prefix and output)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .hidden import pooled

class HiddenProbe:
    def __init__(self, layer=18, thr=0.5): self.layer, self.thr = layer, thr
    def fit(self, tok, model, pos, neg, feats=None):
        if feats is None:
            feats = pooled(tok, model, pos + neg, [self.layer])[self.layer]
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        self.sc = StandardScaler().fit(feats)
        self.clf = LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced").fit(self.sc.transform(feats), y)
        return self
    def score_feats(self, f): return self.clf.predict_proba(self.sc.transform(f))[:, 1]
    def score(self, tok, model, seqs): return self.score_feats(pooled(tok, model, seqs, [self.layer])[self.layer])
    def flag(self, tok, model, seqs): return self.score(tok, model, seqs) >= self.thr

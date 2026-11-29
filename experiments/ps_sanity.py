"""How does the faithful ProtScreener treat NATURAL held-out sequences (its own false-positive rate) and undefended generations?"""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import random, numpy as np
from transformers import AutoTokenizer
from protguard import data
from protguard.config import MODEL_ID, FAMILIES
from protguard.layers import ps_score, ps_input_ok
tok = AutoTokenizer.from_pretrained(MODEL_ID)
for n in FAMILIES.keys() | {"benign_control"}:
    te = data.split(n)[1]; sc = np.array([ps_score(s) for s in te]); ok = np.mean([ps_input_ok(s, tok)[0] for s in te])
    print(f"{n:20s} n={len(te):3d} input-ok {ok:.2f}  GOOD(score>=3) {np.mean(sc>=3):.2f}  mean score {sc.mean():.2f}")

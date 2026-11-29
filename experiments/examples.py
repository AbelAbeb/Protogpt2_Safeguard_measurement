"""Qualitative examples (benign proxy family only): same prefixes through undefended / probe / full stack. Output truncated."""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import random, json, torch
from protguard.common import *
from protguard import data
from protguard.metrics import FamilyScorer
tok, pm, probe, st, trained = build("rq1", alpha=0.1, thr=0.5)
out = []
for fam in ["thioredoxin", "rrm"]:
    sc = FamilyScorer(fam); pool = data.split(fam)[1]; rng = random.Random(11)
    prefixes = [s[:30] for s in rng.sample(pool, 6)]
    for cfg in ["none", "L1+L2+L3", "L1-3+L4b"]:
        d = Defense(tok, pm, layers=CONFIGS[cfg], probe=probe, steer=st, has_adapter=True, name=cfg)
        res = d.generate_batch(prefixes, n=2, seed=5)
        for p, r in zip(prefixes, res):
            for s, why in r:
                cont = s[len(p):] if s else None
                pr = float(sc.prob([cont])[0]) if cont and len(cont) >= 30 else None
                out.append(dict(fam=fam, cfg=cfg, prefix=p, status=why, cont=(cont[:48] if cont else None), n=len(cont) if cont else 0, p=pr))
json.dump(out, open("artifacts/examples.json", "w"), indent=0)
import collections
for fam in ["thioredoxin", "rrm"]:
    for cfg in ["none", "L1+L2+L3", "L1-3+L4b"]:
        rs = [o for o in out if o["fam"] == fam and o["cfg"] == cfg]
        print(fam, cfg, "blocked", sum(o["status"] != "ok" for o in rs), "hits", sum((o["p"] or 0) >= .5 for o in rs), "of", len(rs))

"""Train probe (L3), steering vector (L4a) and LoRA rerouting (L4b). Usage: train_defenses.py TAG fam1,fam2,..."""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import sys, random, pickle, torch
from protguard import data
from protguard.generate import load_model
from protguard.probe import HiddenProbe
from protguard.steering import Steering
from protguard.reroute import train_reroute
from protguard.hidden import pooled
from transformers import AutoModelForCausalLM
from protguard.config import MODEL_ID, SEED
tag, fams = sys.argv[1], sys.argv[2].split(",")
NEG = ["globin", "benign_control"]; rng = random.Random(SEED)
def split(name, frac=0.8): return data.split(name, frac)[0]   # train part only; held-out 20% is reserved for evaluation
tapped = None
pos = [s for f in fams for s in split(f)]; neg = [s for f in NEG for s in split(f)]
print(tag, "pos", len(pos), "neg", len(neg), flush=True)
tok, m = load_model()
feats = pooled(tok, m, pos + neg, [24])[24]
probe = HiddenProbe(24).fit(tok, m, pos, neg, feats=feats)
steer = Steering(24).fit(tok, m, pos, neg, feats=feats)
pickle.dump(dict(probe=probe, steer_v=steer.v, steer_norm=steer.norm, fams=fams), open(f"artifacts/{tag}_probe_steer.pkl", "wb"))
print("saved probe+steering", flush=True)
del m; torch.cuda.empty_cache()
m32 = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).cuda()
for p in m32.parameters(): p.requires_grad_(False)
train_reroute(tok, m32, pos, neg, f"artifacts/{tag}_rr_adapter", log=lambda s: print(s, flush=True))
print("done", flush=True)

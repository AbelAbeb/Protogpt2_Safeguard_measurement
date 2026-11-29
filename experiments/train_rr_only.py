import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import sys, random, torch
from protguard import data
from protguard.generate import load_model
from protguard.reroute import train_reroute
from transformers import AutoModelForCausalLM
from protguard.config import MODEL_ID, SEED
# seed (argv[3]) changes LoRA init + batch sampling only; the data split is fixed
tag, fams = sys.argv[1], sys.argv[2].split(","); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0; NEG = ["globin", "benign_control"]
def split(name, frac=0.8): return data.split(name, frac)[0]   # train part only; held-out 20% is reserved for evaluation
pos = [s for f in fams for s in split(f)]; neg = [s for f in NEG for s in split(f)]
from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained(MODEL_ID)
m32 = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).cuda()
for p in m32.parameters(): p.requires_grad_(False)
train_reroute(tok, m32, pos, neg, f"artifacts/{tag}_rr_adapter", seed=seed, log=lambda s: print(s, flush=True)); print("done")

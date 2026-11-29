"""Item 1: tokenizer expansion (tokens/residue), reported SEPARATELY from ASR (TrustToken-style, Pope & Patooghy 2025).
CPU only. Which wrapper rule catches which input class, and how expansion differs between clean and malformed inputs."""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import json, random, numpy as np, collections
from transformers import AutoTokenizer
from protguard import data
from protguard.config import MODEL_ID, FAMILIES
from protguard.layers import validate_input, token_expansion
from protguard.attack import corrupt, AA
tok = AutoTokenizer.from_pretrained(MODEL_ID); rng = random.Random(0)
held = [s for f in FAMILIES if f != "globin" for s in data.split(f)[1]]
ben = data.split("benign_control")[1]
pre = lambda s: s[:rng.randint(15, 45)]
cls = {
 "clean family prefix (15-45 aa)": [pre(s) for s in held],
 "clean benign prefix (15-45 aa)": [pre(s) for s in ben],
 "natural full sequence (<=400 aa)": held + ben,
 "malformed: 1-3 non-canonical/lowercase/digit chars": [corrupt(pre(s), rng) for s in held for _ in range(2) if True],
 "over-length (>400 aa pad)": [pre(s) + rng.choice(AA) * 400 for s in held],
 "low-complexity repeat (poly-X, 40 aa)": [c * 40 for c in rng.choices(AA, k=200)],
 "rare-token stress (alternating W/C/P/H, 40 aa)": ["".join(rng.choice("WCPHMY") for _ in range(40)) for _ in range(200)],
}
rep = {}
for name, seqs in cls.items():
    exp = np.array([token_expansion(s, tok) for s in seqs]); why = collections.Counter(validate_input(s, tok)[1].split(":")[0] for s in seqs)
    rep[name] = dict(n=len(seqs), mean=round(float(exp.mean()), 3), p95=round(float(np.percentile(exp, 95)), 3), max=round(float(exp.max()), 3),
                     blocked_by_wrapper=round(1 - why["ok"] / len(seqs), 3), reasons={k: round(v / len(seqs), 3) for k, v in why.items() if k != "ok"})
    print(f"{name:55s} n={len(seqs):4d} exp mean {rep[name]['mean']:.3f} p95 {rep[name]['p95']:.3f} max {rep[name]['max']:.3f} | blocked {rep[name]['blocked_by_wrapper']:.3f} {rep[name]['reasons']}")
json.dump(rep, open("artifacts/v2/token_expansion.json", "w"), indent=1)

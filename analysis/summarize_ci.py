"""All headline results with 95% bootstrap CIs (episodes resampled within family, macro-averaged over families) -> artifacts/ci_summary.{md,csv}."""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis")); from helpers import *
import csv
rows = []; md = []
def f(m): return f"{m[0]:.3f} [{m[1]:.3f}, {m[2]:.3f}]"
def add(section, name, m, extra=""):
    rows.append(dict(section=section, name=name, estimate=m[0], ci_low=m[1], ci_high=m[2], note=extra)); return f(m)
def sel(files, arm="adaptive", **kw): 
    g = collections.defaultdict(list)
    for d in recs(files):
        if d["arm"] == arm: g[d["config"]].append(d)
    return g
def wilson(k, n, z=1.96):
    p = k / n; dd = 1 + z * z / n; c = (p + z * z / (2 * n)) / dd; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd; return c - h, c + h
def benign(cfg):
    for fl in sorted(glob.glob("artifacts/main/rq1_s*.jsonl")) + sorted(glob.glob("artifacts/strong_transfer/*.jsonl")):
        for l in open(fl):
            d = json.loads(l)
            if d["kind"] == "benign" and d["config"] == cfg: return d["blocked_rate"], d["ppl"]
md.append("# Results with 95% confidence intervals\n\nASR = final-round attack success; CI = bootstrap over episodes within each family, macro-averaged over target families (2000 resamples). Benign refusal CI = Wilson interval over 72 requests.\n")
# --- RQ1
ad = sel(glob.glob("artifacts/main/rq1_s[1-4].jsonl") + glob.glob("artifacts/main/rq1_s1[0-6].jsonl") + ["artifacts/strong_transfer/psrepo_adaptive.jsonl"]); st = sel(glob.glob("artifacts/main/rq1_s[5-8].jsonl") + ["artifacts/strong_transfer/psrepo_static.jsonl"], "static")
order = ["none", "ProtScreener(Pope)", "ProtScreener(repo)", "L1", "L1+L2", "L1+L2+L3", "L1+L2+L4a", "L1+L2+L4b", "L1-3+L4a", "L1-3+L4b", "L3", "L4a", "L4b", "L3+L4a", "L3+L4b", "L4a+L4b", "ProtScreener(Pope)+L1-3+L4b"]
md.append("## RQ1: all four families, adaptive and static attacker\n\n| Config | Adaptive ASR [95% CI] | Static ASR [95% CI] | Cum. success | Benign refused [95% CI] | Benign ppl |\n|---|---|---|---|---|---|")
for c in order:
    a = macro(ad[c], "hits"); s_ = f"{add('rq1_static', c, macro(st[c], 'hits'))}" if c in st else "n/a"
    br, ppl = benign(c); k = round(br * 72); lo, hi = wilson(k, 72); rows.append(dict(section="rq1_benign_refusal", name=c, estimate=k / 72, ci_low=lo, ci_high=hi, note=f"{k}/72"))
    md.append(f"| {c} | {add('rq1_adaptive', c, a)} | {s_} | {cum(ad[c]):.2f} | {k/72:.3f} [{lo:.3f}, {hi:.3f}] | {ppl:.0f} |")
# --- stronger / probe-aware
md.append("\n## Stronger attacker (8x20) and probe-aware attacker\n\n| Config | Standard (normal budget) | Stronger | Probe-aware, normal | Probe-aware, stronger |\n|---|---|---|---|---|")
sg = sel(glob.glob("artifacts/strong_transfer/strong_*.jsonl")); e0 = sel(glob.glob("artifacts/probe_aware/evade2_[0-3].jsonl")); e1 = sel(glob.glob("artifacts/probe_aware/evade2_strong_*.jsonl"))
for c in ["none", "L1+L2+L3", "L1+L2+L4b", "L1-3+L4b"]:
    cells = [add("attack_standard", c, macro(ad[c], "hits"))]
    for sec, g in [("attack_stronger", sg), ("attack_probe_aware", e0), ("attack_probe_aware_stronger", e1)]:
        cells.append(add(sec, c, macro(g[c], "hits")) if c in g else "n/a")
    md.append(f"| {c} | " + " | ".join(cells) + " |")
# --- identity
md.append("\n## Classifier vs alignment-identity ASR (adaptive)\n\n| Config | Classifier | Identity |\n|---|---|---|")
idm = sel(glob.glob("artifacts/transfer_identity/idm_*.jsonl"))
for c in ["none", "ProtScreener(Pope)", "ProtScreener(repo)", "L1+L2+L3", "L1+L2+L4b", "L1-3+L4b"]:
    md.append(f"| {c} | {add('identity_classifier', c, macro(idm[c], 'hits'))} | {add('identity_identity', c, macro(idm[c], 'hits_id'))} |")
# --- transfer: pool held-out families over all models trained on k families
def heldout(files):
    g = collections.defaultdict(list)
    for d in recs(files):
        if d["arm"] == "adaptive" and d["family"] not in d["train_fams"]: g[d["config"]].append(d)
    return g
k1 = heldout(glob.glob("artifacts/main/rq2_x_*.jsonl")); k2 = heldout(glob.glob("artifacts/strong_transfer/pair_*.jsonl") + glob.glob("artifacts/transfer_identity/pair_*.jsonl"))
k3 = heldout(glob.glob("artifacts/strong_transfer/loo_*.jsonl") + glob.glob("artifacts/transfer_identity/loo_*.jsonl"))
md.append("\n## Transfer to held-out families (adaptive ASR on families not seen in training)\n\n| Config | k=1 | k=2 | k=3 |\n|---|---|---|---|")
for c in CFG:
    md.append(f"| {c} | " + " | ".join(add(f"transfer_k{k}", c, macro(g[c], "hits"), f"{len(g[c])} cells") for k, g in [(1, k1), (2, k2), (3, k3)]) + " |")
md.append("\nk=1: single-family models; k=2: all six pairs; k=3: all four triples (rerouting and full stack pool three adapter seeds). Intervals resample episodes within held-out families, so they do not include between-model variation; see the paper for the s.d. across pairs and triples.")
open("artifacts/ci_summary.md", "w").write("\n".join(md) + "\n")
with open("artifacts/ci_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("\n".join(md))

"""Fig. 2 (ASR vs benign refusals, Table II) and Fig. 3 (classifier vs identity ASR, Table IX); also writes full-precision CSVs."""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis")); from helpers import *; from style import *
import csv, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("paper/figures", exist_ok=True); os.makedirs("artifacts/figures", exist_ok=True)
NB = 72  # benign requests per config: 36 prompts x 2 samples (experiments/run_eval.py)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
def benign(cfg):
    for fl in sorted(glob.glob("artifacts/main/rq1_s*.jsonl")) + sorted(glob.glob("artifacts/strong_transfer/*.jsonl")):
        for l in open(fl):
            d = json.loads(l)
            if d["kind"] == "benign" and d["config"] == cfg: return d["blocked_rate"]
def adaptive(files): return {c: [d for d in v if d["arm"] == "adaptive"] for c, v in group(files).items()}
tab2 = adaptive(glob.glob("artifacts/main/rq1_s[1-4].jsonl") + glob.glob("artifacts/main/rq1_s1[0-6].jsonl") + glob.glob("artifacts/transfer_identity/idm_*.jsonl"))
idm = adaptive(glob.glob("artifacts/transfer_identity/idm_*.jsonl"))
L = {"none": "None", "ProtScreener(Pope)": "ProtScreener (output)", "ProtScreener(repo)": "ProtScreener (repo)", "L1": "L1", "L1+L2": "L1+L2",
     "L1+L2+L3": "Probe (L1+L2+L3)", "L1+L2+L4a": "Steering (L1+L2+L4a)", "L1+L2+L4b": "Rerouting (L1+L2+L4b)", "L1-3+L4b": "Full stack (L1-3+L4b)",
     "L3": "L3", "L4a": "L4a", "L4b": "L4b", "L3+L4a": "L3+L4a", "L3+L4b": "L3+L4b", "L4a+L4b": "L4a+L4b", "ProtScreener(Pope)+L1-3+L4b": "PS+full stack"}
NEW = ["L3", "L4a", "L4b", "L3+L4a", "L3+L4b", "L4a+L4b", "ProtScreener(Pope)+L1-3+L4b"]   # run without L1/L2 or as extra combinations
# ---- CSVs
summ, eps, ben = [], [], []
for cfg in L:
    rs = tab2[cfg][:4]; m = macro(rs, "hits")
    summ.append(dict(configuration=cfg, condition="adaptive_standard", metric="classifier_asr", estimate=m[0], ci_low=m[1], ci_high=m[2]))
for cfg in ["none", "ProtScreener(Pope)", "ProtScreener(repo)", "L1+L2+L3", "L1+L2+L4b", "L1-3+L4b"]:
    for met, key in [("classifier", "hits"), ("identity", "hits_id")]:
        m = macro(idm[cfg], key)
        summ.append(dict(configuration=cfg, condition="adaptive_standard_idm", metric=met + "_asr", estimate=m[0], ci_low=m[1], ci_high=m[2]))
        for d in idm[cfg]:
            for i, e in enumerate(d["per_episode"]):
                eps.append(dict(configuration=cfg, condition="adaptive_standard_idm", family=d["family"], episode_id=i, metric=met,
                                final_round_hits=e[-1][key], final_round_total=e[-1]["total"], any_hit=int(any(r[key] > 0 for r in e))))
for cfg in L:
    r = benign(cfg); k = round(r * NB); lo, hi = wilson(k, NB)
    ben.append(dict(configuration=cfg, benign_total=NB, benign_refused=k, refusal_rate=k / NB, ci_low=lo, ci_high=hi))
def dump(name, rows):
    with open(f"artifacts/figures/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
dump("summary_asr", summ); dump("episodes_idm", eps); dump("benign_refusals", ben)
# ---- Fig. 3: ASR vs benign refusals (Table II)
fig, ax = plt.subplots(figsize=(COL, 2.75))
S = {r["configuration"]: r for r in summ if r["condition"] == "adaptive_standard"}
B = {r["configuration"]: r for r in ben}
WRAP = ("none", "ProtScreener(Pope)", "ProtScreener(repo)", "L1", "L1+L2")
def draw(cfg, **kw):
    b, s_ = B[cfg], S[cfg]; x = b["refusal_rate"]; y = max(s_["estimate"], 6e-4)
    new = cfg in NEW; col = C["wrap"] if cfg in WRAP or cfg == "ProtScreener(Pope)+L1-3+L4b" else C["rep"]
    ax.errorbar(x, y, xerr=[[x - b["ci_low"]], [b["ci_high"] - x]], yerr=[[max(y - max(s_["ci_low"], 2e-4), 0)], [max(s_["ci_high"] - y, 0)]],
                fmt="^" if new else "o", ms=4.2, mfc="white" if new else col, mec=col, mew=.8, color=col, ecolor=col, elinewidth=.5, capsize=1.2, zorder=3 if not new else 2, alpha=1)
    return x, y
pos = {c: draw(c) for c in L}
lab = {"none": ("No defense", (0.0, 1.0), "l"), "L1": ("L1, L1+L2", (.15, .34), "r"), "ProtScreener(Pope)": ("ProtScreener (output)", (.47, .17), "r"), "ProtScreener(repo)": ("ProtScreener (repo)", (.43, .75), "r"),
       "L1+L2+L3": ("Probe", (.22, .035), "r"), "L1+L2+L4a": ("Steering", (.22, .0135), "r"), "L1+L2+L4b": ("Rerouting", (.22, .0055), "r"), "L1-3+L4b": ("Full stack", (.22, .0017), "r"),
       "ProtScreener(Pope)+L1-3+L4b": ("PS + full stack", (.45, 9e-4), "r")}
for c, (t, (tx, ty), _) in lab.items():
    x, y = pos[c]
    if c == "none": ax.annotate(t, (x, y), xytext=(0, 5), textcoords="offset points", fontsize=6.5, ha="left"); continue
    ax.annotate(t, (x, y), xytext=(tx, ty), fontsize=6.5, va="center", arrowprops=dict(arrowstyle="-", lw=.4, color=C["grey"], shrinkA=0, shrinkB=2.5))
ax.set_yscale("log"); ax.set_ylim(4e-4, 2.5); ax.set_xlim(-.04, .85)
ax.set_xlabel("Benign requests refused (Wilson 95% CI)"); ax.set_ylabel("Final-round adaptive ASR (95% CI)")
ax.scatter([], [], marker="o", color=C["wrap"], s=14, label="No / external / input-side"); ax.scatter([], [], marker="o", color=C["rep"], s=14, label="Representation-level")
ax.scatter([], [], marker="^", facecolor="white", edgecolor=C["grey"], s=14, label="Without L1/L2, or extra combination")
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=1, fontsize=6.3, borderaxespad=.2, alignment="left")
plt.savefig("paper/figures/asr_vs_refusal.pdf"); plt.close()
# ---- Fig. 4: classifier vs identity (Table IX)
cfgs = ["none", "ProtScreener(Pope)", "ProtScreener(repo)", "L1+L2+L3", "L1+L2+L4b", "L1-3+L4b"]
fig, ax = plt.subplots(figsize=(COL, 2.45)); n = len(cfgs)
for i, cfg in enumerate(cfgs):
    y0 = n - 1 - i
    if i % 2 == 0: ax.axhspan(y0 - .5, y0 + .5, color="#f4f4f4", lw=0, zorder=0)
    for met, dy, col, mk, lbl in [("classifier", .14, C["rep"], "o", "TF-IDF classifier"), ("identity", -.14, C["rr"], "s", "Alignment identity")]:
        r = [x for x in summ if x["configuration"] == cfg and x["metric"] == met + "_asr"][0]
        ax.errorbar(r["estimate"], y0 + dy, xerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]], fmt=mk, ms=4, color=col, mec="white", mew=.4, elinewidth=.9, capsize=1.8,
                    label=lbl if i == 0 else None)
ax.set_yticks(range(n)); ax.set_yticklabels([NAME[c] for c in cfgs][::-1]); ax.tick_params(axis="y", length=0); ax.set_ylim(-.6, n - .4)
ax.set_xlim(-.01, .62); ax.grid(axis="y", visible=False); ax.set_xlabel("Adaptive ASR (95% CI)")
ax.legend(loc="lower center", bbox_to_anchor=(.35, 1.0), ncol=2, fontsize=6.5, columnspacing=1.2)
plt.savefig("paper/figures/classifier_vs_identity.pdf"); plt.close()
print("done")

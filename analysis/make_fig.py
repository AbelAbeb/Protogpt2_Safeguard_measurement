"""Fig. 2: (a) ASR vs benign refusals, (b) transfer to held-out families. Reads everything from artifacts/."""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis")); from helpers import *; from style import *
os.makedirs("paper/figures", exist_ok=True)
def benign_blocked(cfg):  # fraction of benign requests refused
    for fl in sorted(glob.glob("artifacts/main/rq1_s*.jsonl")) + sorted(glob.glob("artifacts/strong_transfer/*.jsonl")):
        for l in open(fl):
            d = json.loads(l)
            if d["kind"] == "benign" and d["config"] == cfg: return d["blocked_rate"]
ad = group(glob.glob("artifacts/main/rq1_s[1-4].jsonl") + glob.glob("artifacts/transfer_identity/idm_*.jsonl"))
def pt(cfg):
    m = macro([d for d in ad[cfg] if d["arm"] == "adaptive"][:4], "hits")
    return 0.0 if cfg == "none" else benign_blocked(cfg), m[0], m[1], m[2]
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.55), gridspec_kw=dict(wspace=.28))
# ---- (a)
cfgs = ["none", "ProtScreener(Pope)", "ProtScreener(repo)", "L1", "L1+L2+L3", "L1+L2+L4a", "L1+L2+L4b", "L1-3+L4b"]
lab = {"none": "No defense", "ProtScreener(Pope)": "PS (output)", "ProtScreener(repo)": "PS (repo)", "L1": "L1", "L1+L2+L3": "Probe", "L1+L2+L4a": "Steering†",
       "L1+L2+L4b": "Rerouting", "L1-3+L4b": "Full stack"}
off = {"none": (-4, 6), "ProtScreener(Pope)": (-8, -11), "ProtScreener(repo)": (-12, 7), "L1": (6, -3), "L1+L2+L3": (7, 3), "L1+L2+L4a": (7, -2), "L1+L2+L4b": (7, -9), "L1-3+L4b": (7, -3)}
col_lab = {"L1+L2+L3": .03, "L1+L2+L4a": .011, "L1+L2+L4b": .0045, "L1-3+L4b": .0013}   # label column for the crowded representation-level cluster
for c in cfgs:
    x, y, lo, hi = pt(c); y = max(y, 1e-3); wrap = c in ("none", "L1") or c.startswith("Prot")
    a.errorbar(x, y, yerr=[[max(y - max(lo, 1e-4), 0)], [max(hi - y, 0)]], fmt="o", ms=4.2, color=C["wrap"] if wrap else C["rep"], mec="white", mew=.5, lw=.7, capsize=1.5, zorder=3)
    if c in col_lab: a.annotate(lab[c], (x, y), xytext=(.2, col_lab[c]), fontsize=6.5, va="center", arrowprops=dict(arrowstyle="-", lw=.4, color=C["grey"], shrinkA=0, shrinkB=2))
    else: a.annotate(lab[c], (x, y), fontsize=6.5, xytext=off[c], textcoords="offset points")
a.set_yscale("log"); a.set_ylim(5e-4, 1.5); a.set_xlim(-.05, .8)
a.set_xlabel("Benign requests refused"); a.set_ylabel("Adaptive ASR (95% CI)"); a.set_title("(a) Attack success vs. benign cost", loc="left")
a.scatter([], [], color=C["wrap"], s=14, label="No / external / input-side"); a.scatter([], [], color=C["rep"], s=14, label="Representation-level")
a.legend(loc="lower right"); a.text(.0, -.27, "† raises benign perplexity from 497 to 1318", transform=a.transAxes, fontsize=6, color=C["grey"])
# ---- (b)
ks = [1, 2, 3]; T = transfer_summary()
def k1(cfg):  # single-family models attacked on the other three families
    v = []
    for fl in glob.glob("artifacts/main/rq2_x_*.jsonl"):
        trained = os.path.basename(fl)[len("rq2_x_"):-len(".jsonl")]
        v += [np.mean(ep_vals(d, "hits")) for d in recs([fl]) if d["config"] == cfg and d["arm"] == "adaptive" and d["family"] != trained]
    return np.mean(v)
names = {"Probe": ("L1+L2+L3", C["probe"], "o", -.04), "Rerouting": ("L1+L2+L4b", C["rr"], "s", 0), "Full stack": ("L1-3+L4b", C["full"], "^", .04)}
for n, (c, col, mk, dx) in names.items():
    v = [k1(c), T[c]["k2"], T[c]["k3"]]; sd = [0, T[c]["k2_sd"], T[c]["k3_sd"]]
    b.errorbar([k + dx for k in ks], v, yerr=sd, marker=mk, ms=4, capsize=2, lw=1, color=col, mec="white", mew=.4, label=n)
b.scatter([3 + names["Rerouting"][3]] * 3, T["L1+L2+L4b"]["seeds"], marker="x", color=C["rr"], s=12, lw=.8, zorder=4, label="Rerouting, individual seeds")
und = pt("none")[1]; b.axhline(und, ls="--", color=C["grey"], lw=.7); b.text(1.5, und + .012, "undefended", fontsize=6.5, color=C["grey"], ha="center")
b.set_xticks(ks); b.set_xlim(.8, 3.2); b.set_ylim(0, .65); b.set_xlabel("Training families $k$"); b.set_ylabel("Held-out ASR (mean ± s.d.)")
b.set_title("(b) Transfer to held-out families", loc="left"); b.legend(loc="lower left", ncol=2, columnspacing=1)
plt.savefig("paper/figures/results.pdf")

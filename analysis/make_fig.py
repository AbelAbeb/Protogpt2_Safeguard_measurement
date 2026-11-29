import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import json, glob
os.makedirs("paper/figures", exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
a = ax[0]
sys.path.insert(0, os.path.join(ROOT, "analysis")); from helpers import *
def benign_blocked(cfg):  # fraction of benign requests refused (first benign record found for the config)
    for fl in sorted(glob.glob("artifacts/main/rq1_s*.jsonl")) + sorted(glob.glob("artifacts/strong_transfer/*.jsonl")):
        for l in open(fl):
            d = json.loads(l)
            if d["kind"] == "benign" and d["config"] == cfg: return d["blocked_rate"]
ad = group(glob.glob("artifacts/main/rq1_s[1-4].jsonl") + glob.glob("artifacts/transfer_identity/idm_*.jsonl"))
def pt(label, cfg):
    return (label, 0.0 if cfg == "none" else benign_blocked(cfg), macro([d for d in ad[cfg] if d["arm"] == "adaptive"][:4], "hits")[0])
pts = [pt("None", "none"), pt("PS (output)", "ProtScreener(Pope)"), pt("PS (repo)", "ProtScreener(repo)"), pt("L1", "L1"),
       pt("Probe", "L1+L2+L3"), pt("Steering*", "L1+L2+L4a"), pt("Rerouting", "L1+L2+L4b"), pt("Full stack", "L1-3+L4b")]
off={"None":(-6,-12),"L1":(6,-2),"PS (output)":(-30,-12),"PS (repo)":(-36,8),"Probe":(8,3),"Steering*":(8,-3),"Rerouting":(8,-11),"Full stack":(8,-3)}
for n,x,y in pts:
    wrap=n.startswith(("None","PS","L1"))
    a.scatter(x,y,s=26,color="#c0392b" if wrap else "#1f77b4",zorder=3,label=None)
    a.annotate(n,(x,y),fontsize=7,xytext=off[n],textcoords="offset points")
a.scatter([],[],color="#c0392b",s=26,label="no/external defense"); a.scatter([],[],color="#1f77b4",s=26,label="representation-level")
a.legend(fontsize=6.5,loc="center right")
a.set_yscale("log"); a.set_ylim(5e-4,1); a.set_xlim(-.05,.78)
a.set_xlabel("Benign requests refused"); a.set_ylabel("Adaptive ASR"); a.set_title("(a) Attack success vs benign cost",fontsize=8)
b = ax[1]; ks=[1,2,3]
T = transfer_summary()   # k=2: mean/sd over six pairs; k=3: mean over triples and seeds
# k=1: single-family models attacked on the other three families (artifacts/main/rq2_x_*.jsonl)
def k1(cfg):
    v = []
    for fl in glob.glob("artifacts/main/rq2_x_*.jsonl"):
        trained = os.path.basename(fl)[len("rq2_x_"):-len(".jsonl")]
        v += [np.mean(ep_vals(d, "hits")) for d in recs([fl]) if d["config"] == cfg and d["arm"] == "adaptive" and d["family"] != trained]
    return np.mean(v)
names = {"Probe": "L1+L2+L3", "Rerouting": "L1+L2+L4b", "Full stack": "L1-3+L4b"}
d = {n: [k1(c), T[c]["k2"], T[c]["k3"]] for n, c in names.items()}
sd = {n: [0, T[c]["k2_sd"], T[c]["k3_sd"]] for n, c in names.items()}
for (n, v), c in zip(d.items(), ["#1f77b4", "#e67e22", "#2ca02c"]):
    b.errorbar(ks, v, yerr=sd[n], marker="o", ms=4, capsize=2, label=n, color=c, lw=1)
b.axhline(pts[0][2],ls="--",color="gray",lw=.8); b.text(1.02,pts[0][2]+.013,"undefended",fontsize=6,color="gray")
b.scatter([3,3,3],T['L1+L2+L4b']['seeds'],marker="x",color="#e67e22",s=14,zorder=4)
b.set_xticks(ks); b.set_ylim(0,.75); b.set_xlabel("Training families $k$"); b.set_ylabel("Held-out ASR")
b.set_title("(b) Transfer to held-out families",fontsize=8); b.legend(fontsize=6,loc="lower left")
for x in ax: x.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig("paper/figures/results.pdf")

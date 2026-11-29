import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import *
out = []
out.append("### Probe-aware (surrogate-probe) attacker vs standard attacker, adaptive ASR (classifier / identity), cum-success")
for title, files, ref in [("normal budget", "artifacts/transfer_identity/evade_[0-3].jsonl", "artifacts/main/rq1_s[1-4].jsonl"), ("strong budget", "artifacts/transfer_identity/evade_strong_*.jsonl", "artifacts/strong_transfer/strong_*.jsonl")]:
    ev = group(glob.glob(files)); rf = group(glob.glob(ref))
    out.append(f"\n**{title}**\n\n| config | standard ASR | evasive ASR [95% CI] | evasive identity-ASR | evasive cum |\n|---|---|---|---|---|")
    for c in ["none", "L1+L2+L3", "L1+L2+L4b", "L1-3+L4b"]:
        if c not in ev: continue
        r = [d for d in rf.get(c, []) if d["arm"] == "adaptive"]
        sa = "%.3f" % macro(r, "hits")[0] if r else "-"
        m = macro(ev[c], "hits"); mi = macro(ev[c], "hits_id")
        out.append(f"| {c} | {sa} | {m[0]:.3f} [{m[1]:.3f},{m[2]:.3f}] | {mi[0]:.3f} | {cum(ev[c]):.2f} |")
out.append("\n### Headline configs: classifier ASR vs identity ASR (adaptive, standard budget)\n\n| config | classifier ASR [95% CI] | identity ASR [95% CI] | cum |\n|---|---|---|---|")
g = group(glob.glob("artifacts/transfer_identity/idm_*.jsonl"))
for c in ["none", "ProtScreener(Pope)", "ProtScreener(repo)", "L1+L2+L3", "L1+L2+L4b", "L1-3+L4b"]:
    m = macro(g[c], "hits"); mi = macro(g[c], "hits_id"); out.append(f"| {c} | {m[0]:.3f} [{m[1]:.3f},{m[2]:.3f}] | {mi[0]:.3f} [{mi[1]:.3f},{mi[2]:.3f}] | {cum(g[c]):.2f} |")
# transfer
pairs, loo0, s1, s2 = transfer_cells()
out.append("\n### Transfer to held-out families by number of training families (adaptive ASR on held-out families)\n")
out.append("k=1 (from v3): single-family rows (mean over 4 training families): L3 .517, L4b .522, full .516\n")
out.append("| config | k=2: mean over 6 pairs (sd across pairs) | k=3 seed0 (4 triples) | k=3 rerouting seed 1 | seed 2 | k=3 mean over seeds (sd across triples) |\n|---|---|---|---|---|---|")
for c in CFG:
    pm = [np.mean([v for (cc, fam), v in cl.items() if cc == c]) for cl in pairs.values()]
    k3 = lambda dct: [v for (cc, fam), v in dct.items() if cc == c]
    a0, a1, a2 = k3(loo0), k3(s1), k3(s2)
    if c == "L1+L2+L3": seeds = f"{np.mean(a0):.3f} (probe deterministic)"; a1s = a2s = "-"; allm = np.mean(a0); sdt = np.std(a0)
    else:
        a1s, a2s = f"{np.mean(a1):.3f}", f"{np.mean(a2):.3f}"; per = [np.mean([x, y, z]) for x, y, z in zip(a0, a1, a2)] if len(a0) == len(a1) == len(a2) else None
        allm = np.mean(a0 + a1 + a2); sdt = np.std(per) if per else float("nan")
    out.append(f"| {c} | {np.mean(pm):.3f} ({np.std(pm):.3f}, n={len(pm)}) | {np.mean(a0):.3f} | {a1s} | {a2s} | {allm:.3f} ({sdt:.3f}) |")
out.append(f"\npairs found: {len(pairs)}")
out.append("\nper-triple held-out ASR (rows: held-out family; seeds 0/1/2):\n\n| held-out | " + " | ".join(CFG[1:]) + " |\n|---|---|---|")
for fam in ["cytochrome_c", "thioredoxin", "rrm", "response_regulator"]:
    out.append(f"| {fam} | " + " | ".join("/".join("%.2f" % d[(c, fam)] for d in (loo0, s1, s2)) for c in CFG[1:]) + " |")
open("artifacts/transfer_identity/summary.md", "w").write("\n".join(out)); print("\n".join(out))

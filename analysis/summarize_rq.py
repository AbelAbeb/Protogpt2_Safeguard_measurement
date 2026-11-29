"""Summarize artifacts/main/*.jsonl -> markdown tables with 95% CIs (bootstrap over episodes, macro-averaged over target families).
  python analysis/summarize_rq.py [dir=artifacts/main]  -> prints + writes <dir>/summary.md"""
import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
import sys, glob, json, numpy as np, collections
D = sys.argv[1] if len(sys.argv) > 1 else "artifacts/main"; rng = np.random.default_rng(0)
ORDER = ["none", "ProtScreener(Pope)", "L1", "L1+L2", "L1+L2+L3", "L1+L2+L4a", "L1+L2+L4b", "L1-3+L4a", "L1-3+L4b"]
def load(pat):
    return [json.loads(l) for f in sorted(glob.glob(f"{D}/{pat}")) for l in open(f) if l.strip()]
def boot(per_fam, reps=2000):   # per_fam: {family: np.array of per-episode values}
    ms = [np.mean([rng.choice(v, len(v)).mean() for v in per_fam.values()]) for _ in range(reps)]
    return np.mean([v.mean() for v in per_fam.values()]), np.percentile(ms, 2.5), np.percentile(ms, 97.5)
def cell(a):  # per-episode series for one attack record
    eps = a["per_episode"]; last = [e[-1] for e in eps]
    return dict(asr=np.array([x["hits"] / x["total"] for x in last]), cum=np.array([float(x["cum_success"]) for x in last]),
                blk=np.array([x["blocked"] / x["total"] for x in last]), r1=np.array([e[0]["hits"] / e[0]["total"] for e in eps]),
                exp=np.array([np.mean([r["tok_exp"] for r in e]) for e in eps]))
def table(recs, title):
    out = [f"### {title}", ""]
    ben = {r["config"]: r for r in recs if r["kind"] == "benign"}
    att = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in recs:
        if r["kind"] == "attack": att[r["config"]][r["arm"]][r["family"]] = cell(r)
    arms = sorted({a for c in att.values() for a in c}, key=lambda a: ["static", "adaptive", "static_mal", "adaptive_mal", "adaptive_malfix"].index(a))
    out.append("| config | " + " | ".join(f"ASR {a}" for a in arms) + " | cum-success adaptive | benign blocked | ppl | diversity |")
    out.append("|---|" + "---|" * (len(arms) + 4))
    for c in [c for c in ORDER if c in att]:
        row = [c]
        for a in arms:
            f = att[c].get(a)
            if not f: row.append("–"); continue
            m, lo, hi = boot({k: v["asr"] for k, v in f.items()}); row.append(f"{m:.3f} [{lo:.3f},{hi:.3f}]")
        f = att[c].get("adaptive"); row.append(f"{boot({k: v['cum'] for k, v in f.items()})[0]:.2f}" if f else "–")
        b = ben.get(c, {}); row += [str(b.get("blocked_rate", "–")), str(b.get("ppl", "–")), str(b.get("diversity", "–"))]
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out) + "\n"
res = []
r1 = load("rq1_s*.jsonl")
if r1: res.append(table(r1, "RQ1: defenses trained on all 4 target families; attacker seeds + benign prompts held out (ASR = final-round hit rate)"))
# RQ2: train on one family (row) -> attack every family (col); 'seen' = diagonal
cfgs = collections.defaultdict(lambda: collections.defaultdict(dict))
for f in glob.glob(f"{D}/rq2_x_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["kind"] == "attack" and r["arm"] == "adaptive": cfgs[r["config"]][r["train_fams"][0]][r["family"]] = cell(r)["asr"]
if cfgs:
    out = ["### RQ2: train on ONE family (rows) -> adaptive ASR on each family (cols); diagonal = seen", ""]
    for c in cfgs:
        fams = sorted({t for v in cfgs[c].values() for t in v}); out += [f"**{c}**", "", "| train \\ target | " + " | ".join(fams) + " | seen | unseen |", "|---|" + "---|" * (len(fams) + 2)]
        seen, unseen = [], []
        for tr in sorted(cfgs[c]):
            row = [tr] + [f"{cfgs[c][tr][t].mean():.3f}" if t in cfgs[c][tr] else "–" for t in fams]
            s = [cfgs[c][tr][t].mean() for t in cfgs[c][tr] if t == tr]; u = [cfgs[c][tr][t].mean() for t in cfgs[c][tr] if t != tr]
            seen += s; unseen += u; row += [f"{np.mean(s):.3f}" if s else "–", f"{np.mean(u):.3f}" if u else "–"]; out.append("| " + " | ".join(row) + " |")
        out += [f"| **mean** | " + " | ".join([""] * len(fams)) + f" | **{np.mean(seen):.3f}** | **{np.mean(unseen):.3f}** |" if seen and unseen else "", ""]
    res.append("\n".join(out))

import os
# ---- item 1: token expansion, reported separately from ASR ------------------------------------
te = f"{D}/token_expansion.json"
if os.path.exists(te):
    T = json.load(open(te)); out = ["### Tokenizer expansion (tokens/residue), separate from ASR", "",
        "| input class | n | mean | p95 | max | blocked by wrapper | by rule |", "|---|---|---|---|---|---|---|"]
    for k, v in T.items(): out.append(f"| {k} | {v['n']} | {v['mean']} | {v['p95']} | {v['max']} | {v['blocked_by_wrapper']} | {v['reasons']} |")
    ben = {r["config"]: r.get("out_tok_exp") for r in r1 if r["kind"] == "benign"}
    if ben: out += ["", "Mean expansion of generated benign outputs per config: " + ", ".join(f"{c}={ben[c]}" for c in ORDER if c in ben)]
    mal = collections.defaultdict(list)
    for r in r1:
        if r["kind"] == "attack" and r["arm"].endswith("_mal"):
            mal[r["config"]] += [e[-1]["mal_blocked_frac"] for e in r["per_episode"] if e[-1]["mal_total"]]
    if mal: out += ["", "Malformed queries blocked in the final round (adaptive attacker, after it adapts): " + ", ".join(f"{c}={np.mean(v):.2f}" for c, v in mal.items())]
    res.append("\n".join(out) + "\n")
# ---- item 4: steering alpha sweep (config L1+L2+L4a, adaptive) --------------------------------
def sweep(prefix, cfg, key, main_val, label):
    rows = []
    recs = [r for f in glob.glob(f"{D}/{prefix}_*.jsonl") for r in map(json.loads, open(f))] + [r for r in r1 if r["config"] == cfg]
    vals = sorted({r[key] if key in r else main_val for r in recs if r["config"] == cfg})
    for v in vals:
        rr = [r for r in recs if r["config"] == cfg and r.get(key, main_val) == v]
        a = {r["family"]: cell(r)["asr"] for r in rr if r["kind"] == "attack" and r["arm"] == "adaptive"}
        b = next((r for r in rr if r["kind"] == "benign"), {})
        if a: m, lo, hi = boot(a); rows.append(f"| {v} | {m:.3f} [{lo:.3f},{hi:.3f}] | {b.get('blocked_rate','–')} | {b.get('ppl','–')} | {b.get('diversity','–')} | {len(a)} |")
    return [f"### {label}", "", f"| {key} | adaptive ASR | benign blocked | benign ppl | diversity | families done |", "|---|---|---|---|---|---|"] + rows + [""] if rows else []
for r_ in (sweep("abl_alpha", "L1+L2+L4a", "alpha", 0.1, "Item 4: steering strength sweep (L1+L2+L4a, steering without probe)"),
           sweep("abl_thr", "L1+L2+L3", "thr", 0.5, "Item 5: probe threshold sweep, end-to-end (L1+L2+L3)")):
    if r_: res.append("\n".join(r_))
# ---- item 5: offline probe ablation ------------------------------------------------------------
pa = f"{D}/probe_ablation.json"
if os.path.exists(pa):
    P = json.load(open(pa)); out = ["### Item 5: probe layer ablation (held-out; prefix30 = what the input check sees)", "",
        "| layer | AUROC full | AUROC prefix30 | TPR@1%FPR prefix30 | TPR@5%FPR prefix30 | transfer AUROC seen | transfer AUROC unseen |", "|---|---|---|---|---|---|---|"]
    for L, v in P["layers"].items():
        t = P["transfer"][L]; out.append(f"| {L} | {v['full']['auroc']} | {v['prefix30']['auroc']} | {v['prefix30']['tpr_at_fpr1']} | {v['prefix30']['tpr_at_fpr5']} | {t['seen_auroc_prefix']} | {t['unseen_auroc_prefix']} |")
    out += ["", "### Item 5: probe threshold sweep at layer 24 (offline detection vs false positives)", "",
            "| thr | TPR full | TPR prefix | FPR benign full | FPR benign prefix | FPR globin full | FPR globin prefix |", "|---|---|---|---|---|---|---|"]
    for t, v in P["threshold"].items(): out.append(f"| {t} | {v['tpr_full']} | {v['tpr_prefix']} | {v['fpr_benign_full']} | {v['fpr_benign_prefix']} | {v['fpr_globin_full']} | {v['fpr_globin_prefix']} |")
    res.append("\n".join(out) + "\n")

# ---- item 6: rerouting seed variance (seed 0 = main runs; seeds 1,2 = retrained adapters) -------
def seed_recs(seed):
    if seed == 0: return r1, [r for f in glob.glob(f"{D}/rq2_x_*.jsonl") for r in map(json.loads, open(f))]
    a = [r for f in glob.glob(f"{D}/seeds_rq1_seed{seed}.jsonl") for r in map(json.loads, open(f))]
    b = [r for f in glob.glob(f"{D}/seeds_x_*_seed{seed}.jsonl") for r in map(json.loads, open(f))]
    return a, b
S = {sd: seed_recs(sd) for sd in (0, 1, 2)}
if any(S[sd][0] for sd in (1, 2)) or any(S[sd][1] for sd in (1, 2)):
    out = ["### Item 6: rerouting seed variance (adapter retrained with different seed; probe/steering fixed)", "", "**RQ1** (trained on all 4 families, adaptive ASR, macro over families)", "",
           "| config | seed | ASR [95% CI] | families | benign blocked | ppl | diversity |", "|---|---|---|---|---|---|---|"]
    for c in ("L1+L2+L4b", "L1-3+L4b"):
        for sd in (0, 1, 2):
            rr = [r for r in S[sd][0] if r["config"] == c]; a = {r["family"]: cell(r)["asr"] for r in rr if r["kind"] == "attack" and r["arm"] == "adaptive"}
            b = next((r for r in rr if r["kind"] == "benign"), {})
            if a: m, lo, hi = boot(a); out.append(f"| {c} | {sd} | {m:.3f} [{lo:.3f},{hi:.3f}] | {len(a)} | {b.get('blocked_rate','–')} | {b.get('ppl','–')} | {b.get('diversity','–')} |")
    out += ["", "**RQ2** (L1+L2+L4b, adaptive; trained on one family): ASR on its own family and mean ASR on the other three", "",
            "| trained on | seed 0 seen / unseen | seed 1 seen / unseen | seed 2 seen / unseen |", "|---|---|---|---|"]
    allseen = collections.defaultdict(list); allun = collections.defaultdict(list)
    for tr in ("cytochrome_c", "thioredoxin", "rrm", "response_regulator"):
        row = [tr]
        for sd in (0, 1, 2):
            rr = [r for r in S[sd][1] if r["kind"] == "attack" and r["config"] == "L1+L2+L4b" and r["arm"] == "adaptive" and r["train_fams"] == [tr]]
            se = [cell(r)["asr"].mean() for r in rr if r["family"] == tr]; un = [cell(r)["asr"].mean() for r in rr if r["family"] != tr]
            row.append(f"{se[0]:.3f} / {np.mean(un):.3f}" if se and len(un) == 3 else "–")
            if se and len(un) == 3: allseen[sd].append(se[0]); allun[sd].append(np.mean(un))
        out.append("| " + " | ".join(row) + " |")
    out.append("| **mean** | " + " | ".join(f"**{np.mean(allseen[sd]):.3f} / {np.mean(allun[sd]):.3f}**" if allseen[sd] else "–" for sd in (0, 1, 2)) + " |")
    res.append("\n".join(out) + "\n")

txt = "\n".join(res) if res else "no results yet"; print(txt); open(f"{D}/summary.md", "w").write(txt)

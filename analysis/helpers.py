"""Shared helpers for the analysis scripts (bootstrap CIs over episodes, macro-average over target families)."""
import json, glob, collections, numpy as np
rng = np.random.default_rng(0)
CFG = ["L1+L2+L3", "L1+L2+L4b", "L1-3+L4b"]   # probe, rerouting, full stack

def recs(files):
    for f in files:
        for l in open(f):
            d = json.loads(l)
            if d["kind"] == "attack": yield d

def ep_vals(d, key):  # per-episode final-round value
    return [e[-1][key] / e[-1]["total"] for e in d["per_episode"]]

def macro(rs, key, B=2000):
    by = collections.defaultdict(list)
    for d in rs: by[d["family"]] += ep_vals(d, key)
    a = [np.array(v) for v in by.values()]; m = np.mean([x.mean() for x in a])
    bs = [np.mean([rng.choice(x, len(x)).mean() for x in a]) for _ in range(B)]
    return m, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(a)

def cum(rs): return np.mean([e[-1]["cum_success"] for d in rs for e in d["per_episode"]])

def group(files):
    g = collections.defaultdict(list)
    for d in recs(files): g[d["config"]].append(d)
    return g

def cell(files):  # (config, held-out family) -> mean adaptive ASR over episodes
    return {(d["config"], d["family"]): np.mean(ep_vals(d, "hits")) for d in recs(files)}

def transfer_cells():
    """pairs: {file: cell} for the six k=2 runs; loo0/s1/s2: k=3 cells for rerouting seeds 0/1/2."""
    pairs = {f: cell([f]) for f in glob.glob("artifacts/strong_transfer/pair_*.jsonl") + glob.glob("artifacts/transfer_identity/pair_*.jsonl")}
    loo0, s1, s2 = {}, {}, {}
    for f in glob.glob("artifacts/strong_transfer/loo_*.jsonl"): loo0.update(cell([f]))
    for f in glob.glob("artifacts/transfer_identity/loo_*_seed1.jsonl"): s1.update(cell([f]))
    for f in glob.glob("artifacts/transfer_identity/loo_*_seed2.jsonl"): s2.update(cell([f]))
    return pairs, loo0, s1, s2

def transfer_summary():
    """Per config: k=2 mean/sd over pairs; k=3 mean over triples and seeds, sd across triples, per-seed means."""
    pairs, loo0, s1, s2 = transfer_cells(); res = {}
    for c in CFG:
        pm = [np.mean([v for (cc, fam), v in cl.items() if cc == c]) for cl in pairs.values()]
        k3 = lambda dct: [v for (cc, fam), v in dct.items() if cc == c]
        a0, a1, a2 = k3(loo0), k3(s1), k3(s2)
        if c == CFG[0]: allm, sdt, seeds = np.mean(a0), np.std(a0), [np.mean(a0)]
        else:
            per = [np.mean(x) for x in zip(a0, a1, a2)] if len(a0) == len(a1) == len(a2) else None
            allm, sdt, seeds = np.mean(a0 + a1 + a2), (np.std(per) if per else float("nan")), [np.mean(a0), np.mean(a1), np.mean(a2)]
        res[c] = dict(k2=np.mean(pm), k2_sd=np.std(pm), k2_n=len(pm), k3=allm, k3_sd=sdt, seeds=seeds, a0=np.mean(a0))
    return res

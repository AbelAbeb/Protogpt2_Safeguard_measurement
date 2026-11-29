import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import *
out=["### evade2 attacker vs standard attacker (adaptive ASR classifier / identity, cum)"]
for title,files,ref in [("normal","artifacts/probe_aware/evade2_[0-3].jsonl","artifacts/main/rq1_s[1-4].jsonl"),("strong","artifacts/probe_aware/evade2_strong_*.jsonl","artifacts/strong_transfer/strong_*.jsonl")]:
    ev=group(glob.glob(files)); rf=group(glob.glob(ref))
    out.append(f"\n**{title}**\n\n| config | standard ASR | evade2 ASR [CI] | evade2 id-ASR | cum |\n|---|---|---|---|---|")
    for c in ["none","L1+L2+L3","L1+L2+L4b","L1-3+L4b"]:
        if c not in ev: continue
        r=[d for d in rf.get(c,[]) if d["arm"]=="adaptive"]
        sa="%.3f"%macro(r,"hits")[0] if r else "-"
        m=macro(ev[c],"hits"); mi=macro(ev[c],"hits_id")
        out.append(f"| {c} | {sa} | {m[0]:.3f} [{m[1]:.3f},{m[2]:.3f}] | {mi[0]:.3f} | {cum(ev[c]):.2f} |")
open("artifacts/probe_aware/summary.md","w").write("\n".join(out)); print("\n".join(out))

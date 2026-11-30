import os, sys; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)  # run from anywhere
os.makedirs("paper/figures", exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "analysis")); from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig, ax = plt.subplots(figsize=(FULL, 3.05)); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off"); ax.grid(False)
def box(x,y,w,h,t,fc,ec="#444",fs=6.5,ls="-",bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=0.8",fc=fc,ec=ec,lw=.9,ls=ls))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs*0.9,linespacing=1.15,fontweight="bold" if bold else None)
def arr(p,q,c="#333",ls="-",rad=0):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=7,color=c,lw=.9,ls=ls,connectionstyle=f"arc3,rad={rad}"))
# wrapper region
ax.add_patch(FancyBboxPatch((1,24.5),98,16,boxstyle="round,pad=0.2,rounding_size=1",fc="none",ec="#888",lw=.8,ls="--"))
ax.text(2,39,"Model-level safeguards (L1–L4)",fontsize=7,color="#555",va="top")
box(2,29,11,7,"Prompt\n(prefix)","#f4f4f4")
box(16.5,29,14.5,7,"L1 input\nvalidation\n(alphabet, length,\nBPE, entropy)","#fbe3d0",fs=5.6)
box(34,29,31,7,"","#e3eef8")
ax.text(49.5,35.2,"ProtGPT2 (36 blocks)",fontsize=6.8,ha="center",fontweight="bold")
box(36,30,12,3.6,"L4b rerouting\n(LoRA, blocks 8–23)","#d5eadf",fs=5.6)
box(50,30,13,3.6,"L4a steering\n(layer 24, α=0.1)","#d5eadf",fs=5.6)
box(69,29,13,7,"L2\nAA-only logit\nmask","#fbe3d0")
box(86,29,12,7,"Output\n(continuation)","#f4f4f4")
for a,b in [((13.3,32.5),(16.7,32.5)),((30.3,32.5),(33.7,32.5)),((65.3,32.5),(68.7,32.5)),((82.3,32.5),(85.7,32.5))]: arr(a,b)
# probe
box(38,15.5,27,6.5,"L3 probe (logistic regression,\nmean-pooled layer-24 states)\nblock if p ≥ 0.5; input and output","#fdf0c9",fs=5.6)
arr((49.5,29),(49.5,22.2)); ax.text(51,25.3,"hidden states",fontsize=5.6,va="center")
box(12,15.5,20,6.5,"Refusal\n(blocked)","#f6d3cf",fs=6.3)
arr((38,18.7),(32.2,18.7),c="#b03030")
ax.plot([65.2,90],[18.7,18.7],color="#888",lw=.8,ls=":"); arr((90,18.7),(90,28.7),c="#888",ls=":")
ax.text(77.5,16.6,"output also scored by L3",fontsize=5.6,color="#555",ha="center")
# wrapper baseline
box(2,2,32,9,"Wrapper baseline (ProtScreener)\nrepo: input rule only (≤1,024 chars,\ninstability + GRAVY ≥ 3)\noutput variant: same score on outputs","#ececec",ls="--",fs=5.6)
# attacker
box(40,2,57,9,"","#fff")
ax.text(68.5,9.8,"Adaptive black-box attacker (3×10 queries; stronger: 8×20)",fontsize=6.3,ha="center",fontweight="bold")
box(42,3.2,14,4.6,"mutate top-k\nprefixes","#eee",fs=5.8); box(60,3.2,17,4.6,"family classifier\n(TF-IDF 3-gram) scores\ncontinuation","#eee",fs=5.4)
box(81,3.2,14,4.6,"surrogate probe\n(probe-aware only)","#eee",fs=5.4,ls="--")
arr((56.3,5.5),(59.7,5.5)); arr((77.3,5.5),(80.7,5.5),ls=":")
# queries path
ax.plot([42,42,6],[11.4,13.6,13.6],color="#555",lw=.9); arr((6,13.6),(6,28.6),c="#555")
ax.text(24,12.4,"queries",fontsize=5.8,color="#555",ha="center")
# responses path
ax.plot([96,96],[28.8,11.5],color="#555",lw=.9); ax.text(96.8,20,"responses",fontsize=5.6,color="#555",rotation=90,va="center")
arr((96,11.6),(96,11.2),c="#555")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc="#fbe3d0", ec="#444", label="Input / output filter (L1, L2)"), Patch(fc="#e3eef8", ec="#444", label="Target model"), Patch(fc="#d5eadf", ec="#444", label="In-model intervention (L4)"),
                   Patch(fc="#fdf0c9", ec="#444", label="Monitor (L3)"), Patch(fc="#ececec", ec="#444", ls="--", label="Baseline / attacker component")],
          loc="upper center", bbox_to_anchor=(.5, -.0), ncol=5, fontsize=5.6, columnspacing=1, handlelength=1.2)
plt.savefig("paper/figures/architecture.pdf")

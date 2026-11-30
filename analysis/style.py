"""Shared figure style: IEEE-column sizes, serif text matching the paper, colour-blind-safe (Okabe-Ito) palette."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL, FULL = 3.45, 7.16                       # IEEE column / page width in inches
C = dict(wrap="#D55E00", rep="#0072B2", probe="#0072B2", rr="#E69F00", full="#009E73", grey="#6b6b6b", light="#d9d9d9")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .5, "axes.axisbelow": True,
    "legend.frameon": False, "legend.handletextpad": .4, "legend.borderaxespad": .3,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .02})
# one display name per configuration, used by every figure
NAME = {"none": "No defense", "ProtScreener(Pope)": "ProtScreener (output)", "ProtScreener(repo)": "ProtScreener (repo)", "L1": "L1", "L1+L2": "L1+L2",
        "L1+L2+L3": "Probe (L1+L2+L3)", "L1+L2+L4a": "Steering (L1+L2+L4a)", "L1+L2+L4b": "Rerouting (L1+L2+L4b)", "L1-3+L4b": "Full stack (L1–3+L4b)"}

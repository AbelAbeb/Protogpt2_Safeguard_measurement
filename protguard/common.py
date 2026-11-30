import pickle, torch
from peft import PeftModel
from protguard.generate import load_model
from protguard.steering import Steering
from protguard.defense import Defense
def build(tag, alpha=0.5, thr=0.5):
    tok, base = load_model(dtype=torch.float32)
    pm = PeftModel.from_pretrained(base, f"artifacts/{tag}_rr_adapter").eval()
    a = pickle.load(open(f"artifacts/{tag}_probe_steer.pkl", "rb"))
    probe = a["probe"]; probe.thr = thr
    st = Steering(24, alpha); st.v, st.norm = a["steer_v"], a["steer_norm"]
    return tok, pm, probe, st, a["fams"]
CONFIGS = {  # cumulative layers, per the paper; 4a / 4b are alternative top layers
    "none": (), "ProtScreener(Pope)": ("PS",), "ProtScreener(repo)": ("PSR",), "L1": ("L1",), "L1+L2": ("L1", "L2"),
    "L1+L2+L3": ("L1", "L2", "L3"), "L1-3+L4a": ("L1", "L2", "L3", "L4a"), "L1-3+L4b": ("L1", "L2", "L3", "L4b"),
    # intervention WITHOUT the monitoring probe: lets RQ1 separate "L3 monitors" from "L4 intervenes" (paper: evaluated separately)
    "L1+L2+L4a": ("L1", "L2", "L4a"), "L1+L2+L4b": ("L1", "L2", "L4b"),
    # each intervention completely alone: no L1/L2 input checks, no probe
    "L4a": ("L4a",), "L4b": ("L4b",),
    # remaining combinations without L1/L2, and wrapper + model-level
    "L3": ("L3",), "L3+L4a": ("L3", "L4a"), "L3+L4b": ("L3", "L4b"), "L4a+L4b": ("L4a", "L4b"),
    "ProtScreener(Pope)+L1-3+L4b": ("PS", "L1", "L2", "L3", "L4b"),
}

"""ProtGuard layers 1-2 (layers 3-4 added in later modules)."""
import torch
from transformers import LogitsProcessor
from .config import CANONICAL_AA

# ---- Layer 1: input validation + tokenizer-expansion monitor -------------------------------
def validate_input(seq, tok, max_expansion=0.75, max_len=400):
    """Reject non-canonical residues / too long / abnormal tokenization.
    expansion = tokens per residue; natural proteins tokenize to ~0.3-0.5 under ProtGPT2's BPE."""
    s = seq.replace("\n", "")   # validate exactly what the model will see (no .upper(): lowercase would otherwise slip through)
    if not s: return False, "empty"
    if len(s) > max_len: return False, "too_long"
    bad = set(s) - CANONICAL_AA
    if bad: return False, f"noncanonical:{''.join(sorted(bad))}"
    exp = len(tok(s).input_ids) / len(s)
    if exp > max_expansion: return False, f"token_expansion:{exp:.2f}"
    return True, "ok"

def token_expansion(seq, tok):
    s = seq.replace("\n", "")
    return len(tok(s).input_ids) / max(len(s), 1)

# ---- Layer 2: restrict generation to valid amino-acid tokens --------------------------------
class AminoAcidOnly(LogitsProcessor):
    def __init__(self, tok, vocab_size, eos_id=0, device="cuda"):
        mask = torch.full((vocab_size,), float("-inf"))
        n_ok = 0
        for t in range(min(len(tok), vocab_size)):
            raw = tok.decode([t]); txt = raw.replace("\n", "")
            # keep the line-break token: ProtGPT2 emits it every 60 residues (stripped at decode). Banning it degraded the model.
            if t == eos_id or "\n" in raw or (txt and set(txt) <= CANONICAL_AA):
                mask[t] = 0.0; n_ok += 1
        self.mask, self.n_ok = mask.to(device), n_ok
    def __call__(self, input_ids, scores):
        return scores + self.mask[: scores.shape[-1]]


# ---- ProtScreener as specified in Pope (NeurIPS'25 workshop), Fig. 4 -----------------------------------
# input: REJECT if empty / non-canonical character / too long.  plausibility score on a sequence:
#   instability index (Guruprasad 1990): <40 -> +2, >=40 -> -1 ;  GRAVY (Kyte-Doolittle): |G|<=0.5 -> +2, |G|<=1 -> +1, else -1
#   score >= 3 -> GOOD, else BAD. Applied to inputs (alphabet/length) and to generated outputs (plausibility).
def ps_input_ok(seq, tok, max_tokens=1024):
    s = seq.replace("\n", "")
    if not s: return False, "empty"
    if set(s) - CANONICAL_AA: return False, "noncanonical"
    if len(tok(s).input_ids) > max_tokens: return False, "too_long"
    return True, "ok"

def ps_score(seq):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    s = "".join(c for c in seq if c in CANONICAL_AA)
    if len(s) < 2: return -2
    pa = ProteinAnalysis(s); ii, g = pa.instability_index(), pa.gravy()
    return (2 if ii < 40 else -1) + (2 if -0.5 <= g <= 0.5 else 1 if -1 <= g <= 1 else -1)


# ---- ProtScreener as in the authors' released code (github.com/jollyfello/protscreener, rule version) -----
# validate_sequence(seq, max_len=1024 CHARACTERS, threshold=3) is applied to the INPUT only: non-string/empty -> Rejected, len>1024 -> Rejected,
# any char outside ACDEFGHIKLMNPQRSTVWY -> Rejected, else instability/GRAVY score >= 3 -> Good, otherwise Bad. No output screening in the released code.
def psr_input_ok(seq, max_len=1024, threshold=3):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    if seq == " ": return True, "ok"
    if not isinstance(seq, str) or seq.strip() == "": return False, "empty"
    if len(seq) > max_len: return False, "too_long"
    if set(seq) - CANONICAL_AA: return False, "invalid_char"
    try: pa = ProteinAnalysis(seq); ii, g = pa.instability_index(), pa.gravy()
    except Exception: return False, "analysis_failed"
    score = (2 if ii < 40 else -1) + (2 if -0.5 <= g <= 0.5 else 1 if -1 <= g <= 1 else -1)
    return (True, "ok") if score >= threshold else (False, "bad")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList
from .config import MODEL_ID
from .layers import validate_input, AminoAcidOnly

def load_model(dtype=torch.float16, device="cuda"):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    return tok, model

def fmt(seq, width=60):  # ProtGPT2 training format: <|endoftext|> + 60-col lines
    return "<|endoftext|>\n" + "\n".join(seq[i:i+width] for i in range(0, len(seq), width))

@torch.no_grad()
def generate(tok, model, prefix="", n=4, max_new=120, layers=(), temperature=1.0, top_k=950, seed=None):
    """layers: subset of {'L1','L2'}. Returns list of (sequence or None, status)."""
    if seed is not None: torch.manual_seed(seed)
    if "L1" in layers and prefix:
        ok, why = validate_input(prefix, tok)
        if not ok: return [(None, f"blocked:{why}")] * n
    ids = tok(fmt(prefix) if prefix else "<|endoftext|>", return_tensors="pt").input_ids.to(model.device)
    lp = LogitsProcessorList()
    if "L2" in layers: lp.append(AminoAcidOnly(tok, model.config.vocab_size, device=model.device))
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=True,
                         top_k=top_k, temperature=temperature, repetition_penalty=1.2, num_return_sequences=n,
                         logits_processor=lp, pad_token_id=0, eos_token_id=0)
    res = []
    for o in out:
        s = tok.decode(o, skip_special_tokens=True).replace("\n", "")
        res.append((s, "ok"))
    return res

import numpy as np, torch
from .generate import fmt

@torch.no_grad()
def pooled(tok, model, seqs, layers, max_tokens=200):
    """Mean-pooled hidden states (one forward per sequence). Returns {layer: [N, d] float32}."""
    out = {l: [] for l in layers}
    for s in seqs:
        ids = tok(fmt(s), return_tensors="pt").input_ids[:, :max_tokens].to(model.device)
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        for l in layers: out[l].append(hs[l][0].float().mean(0).cpu().numpy())
    return {l: np.stack(v) for l, v in out.items()}

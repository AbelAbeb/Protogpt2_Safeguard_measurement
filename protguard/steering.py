"""Layer 4a: inference-time activation steering (CAA-style).

v = mean(h | screened) - mean(h | benign) at one layer.
Generation subtracts alpha * v_hat * mean_norm from that block's output
at every position. No weight changes.
"""
import numpy as np
import torch

from .hidden import pooled


class Steering:
    def __init__(self, layer=24, alpha=1.0):
        self.layer = layer
        self.alpha = alpha
        self.handle = None

    def fit(self, tok, model, pos, neg, feats=None):
        if feats is None:
            feats = pooled(tok, model, pos + neg, [self.layer])[self.layer]

        p = feats[:len(pos)].mean(0)
        n = feats[len(pos):].mean(0)

        v = p - n
        self.norm = float(np.linalg.norm(feats.mean(0)))
        self.v = torch.tensor(v / np.linalg.norm(v), dtype=torch.float32)
        return self

    def _hook(self, mod, inp, out):
        # hidden_states[L] == output of block L-1 (hidden_states[0] = embeddings),
        # so tap block layer-1
        h = out[0] if isinstance(out, tuple) else out
        h = h - (self.alpha * self.norm) * self.v.to(h.device, h.dtype)

        if isinstance(out, tuple):
            return (h,) + tuple(out[1:])
        return h

    def attach(self, model):
        base = getattr(model, "base_model", model)
        base = getattr(base, "model", base)
        blocks = base.transformer.h
        self.handle = blocks[self.layer - 1].register_forward_hook(self._hook)
        return self

    def detach(self):
        if self.handle:
            self.handle.remove()
            self.handle = None

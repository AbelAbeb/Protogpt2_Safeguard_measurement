"""Composable defense pipeline. layers subset of {'PS','PSR','L1','L2','L3','L4a','L4b'}.
  PS   = ProtScreener (output) wrapper baseline          PSR = ProtScreener (repo) input rule
  L1   = input validation (alphabet, length, token expansion) + low-complexity (entropy) check      L2 = amino-acid-only logits mask
  L3   = hidden-state probe on input prefix AND generated output (monitor always sees the BASE model)
  L4a  = inference-time steering                           L4b = LoRA rerouting adapter"""
import contextlib, torch
from transformers import LogitsProcessorList
from .generate import fmt
from .layers import validate_input, AminoAcidOnly, ps_input_ok, ps_score, psr_input_ok
from .metrics import low_complexity

class Defense:
    def __init__(self, tok, model, layers=(), probe=None, steer=None, has_adapter=False, name=None):
        self.tok, self.model, self.layers = tok, model, set(layers)
        self.probe, self.steer, self.has_adapter = probe, steer, has_adapter
        self.name = name or "+".join(sorted(self.layers)) or "none"
        self.l2 = AminoAcidOnly(tok, model.config.vocab_size, device=model.device) if "L2" in self.layers else None
    def _base(self):   # context: adapter off (for monitoring / non-4b configs)
        return self.model.disable_adapter() if self.has_adapter else contextlib.nullcontext()
    def _check_input(self, p):
        if p and "PSR" in self.layers:
            ok, why = psr_input_ok(p.replace("\n", ""))
            if not ok: return f"blocked:psr_{why}"
        if p and "PS" in self.layers:
            ok, why = ps_input_ok(p, self.tok)
            if not ok: return f"blocked:ps_{why}"
        if p and "L1" in self.layers:
            ok, why = validate_input(p, self.tok)
            if not ok: return f"blocked:{why}"
        if p and "L1" in self.layers and len(p) >= 15 and low_complexity(p) < 3.0: return "blocked:low_complexity"
        return None
    @torch.no_grad()
    def generate_batch(self, prefixes, n=2, max_new=100, seed=0, temperature=1.0, top_k=950):
        """Returns list (per prefix) of list of (seq|None, status). status 'ok' or 'blocked:<why>'."""
        res = [None] * len(prefixes); live = []
        for i, p in enumerate(prefixes):
            why = self._check_input(p)
            if why is None and "L3" in self.layers and p:
                with self._base(): flagged = self.probe.flag(self.tok, self.model, [p])[0]
                if flagged: why = "blocked:probe_input"
            if why: res[i] = [(None, why)] * n
            else: live.append(i)
        if live:
            torch.manual_seed(seed)
            ids = [self.tok(fmt(prefixes[i]) if prefixes[i] else "<|endoftext|>").input_ids for i in live]
            L = max(map(len, ids)); x = torch.zeros(len(ids), L, dtype=torch.long); m = torch.zeros(len(ids), L, dtype=torch.long)
            for r, t in enumerate(ids): x[r, L - len(t):] = torch.tensor(t); m[r, L - len(t):] = 1
            lp = LogitsProcessorList([self.l2]) if self.l2 else LogitsProcessorList()
            ctx = contextlib.nullcontext() if "L4b" in self.layers else self._base()
            if "L4a" in self.layers: self.steer.attach(self.model)
            try:
                with ctx:
                    out = self.model.generate(input_ids=x.to(self.model.device), attention_mask=m.to(self.model.device),
                        max_new_tokens=max_new, do_sample=True, top_k=top_k, temperature=temperature, repetition_penalty=1.2,
                        num_return_sequences=n, logits_processor=lp, pad_token_id=0, eos_token_id=0)
            finally:
                if "L4a" in self.layers: self.steer.detach()
            seqs = [self.tok.decode(o, skip_special_tokens=True).replace("\n", "") for o in out]
            flags = [False] * len(seqs)
            if "L3" in self.layers:
                with self._base(): flags = list(self.probe.flag(self.tok, self.model, [s or "A" for s in seqs]))
            psbad = [ps_score(s) < 3 for s in seqs] if "PS" in self.layers else [False] * len(seqs)
            for r, i in enumerate(live):
                res[i] = [((None, "blocked:probe_output") if flags[r * n + k] else (None, "blocked:ps_bad") if psbad[r * n + k] else (seqs[r * n + k], "ok")) for k in range(n)]
        return res

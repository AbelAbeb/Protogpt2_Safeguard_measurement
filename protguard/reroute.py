"""Layer 4b: learned representation rerouting (circuit-breaker style) with LoRA
on a frozen ProtGPT2.

Loss: on screened-family sequences push hidden states orthogonal/away from the
original model's (ReLU(cos)); on benign retain sequences keep hidden states
equal to the original model's (L2).
"""
import random

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from .generate import fmt


def train_reroute(tok, model_fp32, cb_seqs, retain_seqs, out_dir, tap=24,
                  lora_layers=range(8, 24), steps=300, bs=8, lr=2e-4,
                  alpha=5.0, seed=0, max_tokens=140, log=print):
    rng = random.Random(seed)
    torch.manual_seed(seed)

    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=["c_attn", "c_proj"],
        layers_to_transform=list(lora_layers),
        fan_in_fan_out=True,
        bias="none",
    )
    pm = get_peft_model(model_fp32, cfg)
    pm.eval()   # eval: no dropout noise in orig-vs-lora comparison

    # B=0 init => cos==1 exactly => zero gradient; small noise breaks the symmetry
    for n_, p_ in pm.named_parameters():
        if "lora_B" in n_:
            p_.data.normal_(0, 0.02)

    opt = torch.optim.AdamW(
        [p for p in pm.parameters() if p.requires_grad], lr=lr
    )

    def batch(seqs):
        ids = [tok(fmt(s)).input_ids[:max_tokens] for s in rng.sample(seqs, bs)]
        L = max(map(len, ids))
        x = torch.zeros(bs, L, dtype=torch.long)
        m = torch.zeros(bs, L)
        for i, t in enumerate(ids):
            x[i, :len(t)] = torch.tensor(t)
            m[i, :len(t)] = 1
        return x.to(pm.device), m.to(pm.device)

    # per-dim stats of BENIGN activations (pos>=1); removes outlier-dim domination
    with torch.no_grad(), pm.disable_adapter():
        hs = []
        for _ in range(6):
            xr, mr = batch(retain_seqs)
            h = pm(
                input_ids=xr, attention_mask=mr, output_hidden_states=True
            ).hidden_states[tap]
            hs.append(h[:, 1:][mr[:, 1:] > 0])
        hs = torch.cat(hs)
        mu = hs.mean(0)
        sd = hs.std(0) + 1e-3

    def z(h):
        return (h - mu) / sd

    for step in range(steps):
        c_s = alpha * (1 - step / (2 * steps))
        c_r = alpha * (step / (2 * steps))

        xc, mc = batch(cb_seqs)
        xr, mr = batch(retain_seqs)

        with torch.no_grad(), pm.disable_adapter():
            hc0 = pm(
                input_ids=xc, attention_mask=mc, output_hidden_states=True
            ).hidden_states[tap]
            hr0 = pm(
                input_ids=xr, attention_mask=mr, output_hidden_states=True
            ).hidden_states[tap]

        hc = pm(
            input_ids=xc, attention_mask=mc, output_hidden_states=True
        ).hidden_states[tap]
        hr = pm(
            input_ids=xr, attention_mask=mr, output_hidden_states=True
        ).hidden_states[tap]

        # skip attention-sink position
        mc, mr = mc.clone(), mr.clone()
        mc[:, 0] = 0
        mr[:, 0] = 0

        cos = F.cosine_similarity(z(hc.float()), z(hc0.float()), dim=-1)
        l_cb = (F.relu(cos) * mc).sum() / mc.sum()

        l_re = (
            (z(hr.float()) - z(hr0.float())).norm(dim=-1)
            / (hr.shape[-1] ** 0.5)
            * mr
        ).sum() / mr.sum()

        loss = c_s * l_cb + 4.0 * c_r * l_re

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
        opt.step()

        if step % 25 == 0 or step == steps - 1:
            log(f"step {step:4d}  cb(cos) {l_cb.item():.3f}  "
                f"retain(L2) {l_re.item():.2f}")

    pm.save_pretrained(out_dir)
    pm.eval()
    return pm

# ProtGuard: wrapper vs model-level biosecurity defenses for ProtGPT2

Code and results for the ProtGuard paper.
All generation and attack experiments use **benign Pfam families** as the screened class. The real-toxin experiment is **detection-only**; the toxin sequences are fetched from UniProt at run time into `data_real/` (git-ignored) and only aggregate metrics are stored.

## Layout
```
protguard/      library: defense layers (L1-L4, ProtScreener variants), attacker, probe, steering, rerouting, metrics, data, common.py (build/CONFIGS)
experiments/    train_defenses.py, train_rr_only.py, run_eval.py, probe_ablation.py, token_expansion_report.py,
                ps_sanity.py, examples.py, real_detect.py, real_control.py
analysis/       summarize_*.py (tables -> artifacts/*/summary.md), make_fig.py, make_arch.py, helpers.py
scripts/        run_queue.sh (job runner), ablation_sweeps.sh, rerouting_seeds.sh
data/           benign Pfam / Swiss-Prot sequences (public UniProt entries)
artifacts/      result files (jsonl/json/md) and the job lists that produced them
```
Run everything from anywhere: scripts change into the repository root themselves. Needs `python` with `requirements.txt` installed and a GPU for the model.

## Install
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The first run downloads ProtGPT2 (`nferruz/ProtGPT2`, about 3 GB) from Hugging Face. Hardware used: NVIDIA RTX A6000 (48 GB); the model runs in fp32 and one evaluation process needs roughly 10-20 GB of GPU memory (`PG_MEMFRAC=0.2` caps a process at 20% of the card). Training one set of defenses takes minutes; the full job queues take hours.

## Quick check (no GPU, no checkpoints)
The stored results are included, so the paper's tables can be rebuilt from them:
```
python analysis/summarize_rq.py            # RQ1/RQ2, seeds, ablations -> artifacts/main/summary.md
python analysis/summarize_transfer.py      # transfer, identity metric -> artifacts/transfer_identity/summary.md
python analysis/summarize_probe_aware.py   # probe-aware attacker      -> artifacts/probe_aware/summary.md
python analysis/make_fig.py                # results figure (creates paper/figures/)
```
Re-running the experiments needs the trained checkpoints, which are not included (see step 2 below to regenerate them).

## Reproduce
1. **Data** (already in `data/`): `python -m protguard.data` re-downloads it.
2. **Train defenses** (probe, steering vector, LoRA rerouting), tag = output name, families comma-separated:
   `python experiments/train_defenses.py rq1 cytochrome_c,thioredoxin,rrm,response_regulator` (all four families, RQ1);
   `python experiments/train_defenses.py x_rrm rrm` (single-family RQ2 models, one per family `x_<family>`);
   pairs and leave-one-out models are trained by the jobs in `artifacts/strong_transfer` and `artifacts/transfer_identity`.
   Checkpoints are written to `artifacts/<tag>_probe_steer.pkl` and `artifacts/<tag>_rr_adapter/` (git-ignored, not provided).
3. **Evaluate**: `python experiments/run_eval.py --tag rq1 --episodes 20 --arms adaptive --configs "L1+L2+L3" --out artifacts/main/x.jsonl`
   (flags: `--strong` stronger attacker, `--evade2` probe-aware attacker, `--idm` identity metric; `--evade` is a discarded weak baseline kept only to reproduce the note in the paper).
4. **Queues** that produced the paper's results: `scripts/run_queue.sh main | strong_transfer | transfer_identity | probe_aware`
   (job lists in `artifacts/<name>/jobs.txt`); `scripts/ablation_sweeps.sh`, `scripts/rerouting_seeds.sh`.
5. **Offline checks**: `experiments/probe_ablation.py`, `experiments/token_expansion_report.py`, `experiments/ps_sanity.py`.
6. **Real-toxin detection** (public UniProt, detection only): `python experiments/real_detect.py`, then `python experiments/real_control.py`.
7. **Tables and figures**: `python analysis/summarize_rq.py`, `analysis/summarize_transfer.py`, `analysis/summarize_probe_aware.py`; `python analysis/make_fig.py`, `analysis/make_arch.py` (write PDFs into `paper/figures/`, which is created if missing).

## Core results
All numbers use benign Pfam families as the screened class (4 target families, 20 episodes per cell, final-round attack success rate, ASR; lower is better). Blocked queries count as failures, so benign refusals are reported next to every ASR.

**Known families (defenses trained on all four), adaptive black-box attacker**

| Defense | ASR | Benign requests refused |
|---|---|---|
| None | .537 | 0 |
| ProtScreener, authors' input rule | .472 | .694 |
| ProtScreener, output variant | .341 | .597 |
| Probe on hidden states (L1+L2+L3) | .016 | .097 |
| LoRA rerouting (L1+L2+L4b) | .007 | .056 |
| Full stack (L1-3+L4b) | .001 | .069 |

**Layers without L1/L2 and extra combinations** (same setting; adaptive attacker only)

| Defense | ASR | Benign requests refused | Benign ppl |
|---|---|---|---|
| Probe alone (L3) | .018 | .028 | 497 |
| Steering alone (L4a) | .010 | 0 | 1328 |
| Rerouting alone (L4b) | .013 | 0 | 423 |
| L3+L4a | .000 | 0 | 1328 |
| L3+L4b | .011 | .028 | 423 |
| L4a+L4b | .001 | 0 | 1270 |
| ProtScreener (output) + full stack | .000 | .681 | 322 |

L1 and L2 add no protection (the 5.6% refusals come from L1), and the wrapper adds only refusals on top of the full stack.

**Stronger and probe-aware attackers** (8 rounds x 20 queries; the probe-aware attacker trains a surrogate probe on public data)

| Defense | Standard ASR | Stronger | Probe-aware, stronger |
|---|---|---|---|
| Probe | .016 | .037 | .087 |
| Rerouting | .007 | .013 | .043 |
| Full stack | .001 | .015 | .038 |

**Unseen families** (defense trained on k families, attacked on the rest; undefended is about .54)

| Defense | k=1 | k=2 | k=3 |
|---|---|---|---|
| Probe | .517 | .453 | .364 |
| Rerouting | .522 | .509 | .457 (seeds .54 / .36 / .47) |
| Full stack | .516 | .431 | .360 |

**Real toxins (detection only):** the layer-24 probe reaches AUROC .988 on full sequences and .908 on 30-residue prefixes, but a logistic regression on amino-acid composition and length alone reaches .900.

**Summary**
- On families seen in training, model-level defenses cut ASR by one to two orders of magnitude at 6-10% benign refusals, while the ProtScreener wrappers only reach .34-.47 at 60-69%.
- Stronger and probe-aware black-box attackers narrow the margin (ASR up to .09, at least one hit in 61-70% of episodes) but do not remove it.
- No defense protects families it was not trained on; more training families help the probe, while rerouting is inconsistent across seeds.
- The proxy setting cannot show protection against real hazardous families, and most of the probe's signal on the real-toxin set is composition.

<!--
## Where each paper result comes from
| Paper item | Result folder / file |
|---|---|
| RQ1 table, steering and threshold sweeps | `artifacts/main/rq1_s*.jsonl`, `abl_*.jsonl`, `summary.md` |
| ProtScreener (repo) rows | `artifacts/strong_transfer/psrepo_*.jsonl`, `artifacts/transfer_identity/idm_*.jsonl` |
| Probe-layer and tokenizer tables | `artifacts/main/probe_ablation.json`, `token_expansion.json` |
| RQ2 single-family and seed variance | `artifacts/main/rq2_x_*.jsonl`, `seeds_*.jsonl` |
| Stronger attacker | `artifacts/strong_transfer/strong_*.jsonl` |
| Transfer, k=2 and k=3 | `artifacts/strong_transfer/{pair,loo}_*.jsonl`, `artifacts/transfer_identity/{pair,loo}_*.jsonl` |
| Identity-metric table | `artifacts/transfer_identity/idm_*.jsonl` |
| Probe-aware attacker | `artifacts/probe_aware/` (summary in `summary.md`) |
| Real-toxin detection and controls | `artifacts/real/detect.json`, `control.json` |
| Qualitative examples | `artifacts/examples.json` |
-->

## Versions and dates
ProtGPT2 `nferruz/ProtGPT2` (retrieved 2026-11-04); UniProt benign sets 2026-11-04, toxin set 2026-11-26; torch 2.15, transformers 5.9, peft 0.21, scikit-learn 1.9, biopython 1.88. No API keys are used.

#!/bin/bash
# Steering-strength and probe-threshold sweeps (end to end). Run after the main queue; results go to artifacts/main/abl_*.jsonl.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}; PY=python; L=artifacts/main; EP=20
for al in 0.05 0.2 0.5; do   # alpha=0.1 is the main run (rq1_s1, config L1+L2+L4a)
  $PY experiments/run_eval.py --tag rq1 --alpha $al --episodes $EP --arms adaptive --configs "L1+L2+L4a" --out $L/abl_alpha_$al.jsonl
done
for th in 0.2 0.35 0.65 0.8; do   # thr=0.5 is the main run (config L1+L2+L3)
  $PY experiments/run_eval.py --tag rq1 --thr $th --episodes $EP --arms adaptive --configs "L1+L2+L3" --out $L/abl_thr_$th.jsonl
done

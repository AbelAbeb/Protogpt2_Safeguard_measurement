#!/bin/bash
# Rerouting seed variance: retrain ONLY the LoRA adapter with seeds 1,2 (seed 0 = existing runs). Probe/steering are deterministic -> reused.
cd "$(dirname "$0")/.."
PY=python; L=artifacts/main; EP=20
job() {  # job BASE_TAG FAMILIES(comma) SEED CONFIGS TARGETS_ARG
  base=$1; fams=$2; seed=$3; cfgs=$4; tag=${base}_seed$seed
  cp -n artifacts/${base}_probe_steer.pkl artifacts/${tag}_probe_steer.pkl
  for try in 1 2 3; do
    [ -f artifacts/${tag}_rr_adapter/adapter_config.json ] || $PY experiments/train_rr_only.py $tag $fams $seed >> $L/seeds_train_$tag.log 2>&1
    $PY experiments/run_eval.py --tag $tag --episodes $EP --arms adaptive --out $L/seeds_$tag.jsonl --configs "$cfgs" && break; sleep 60
  done
}
R1="L1+L2+L4b,L1-3+L4b"; R2="L1+L2+L4b"
ALLF="cytochrome_c,thioredoxin,rrm,response_regulator"
( export CUDA_VISIBLE_DEVICES=0; for s in 1 2; do job rq1 $ALLF $s "$R1"; job x_cytochrome_c cytochrome_c $s "$R2"; job x_thioredoxin thioredoxin $s "$R2"; done ) > $L/seeds_gpu0.log 2>&1 &
( export CUDA_VISIBLE_DEVICES=1; for s in 1 2; do job x_rrm rrm $s "$R2"; job x_response_regulator response_regulator $s "$R2"; done ) > $L/seeds_gpu1.log 2>&1 &
wait

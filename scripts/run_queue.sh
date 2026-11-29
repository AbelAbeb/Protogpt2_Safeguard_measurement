#!/bin/bash
# Usage: scripts/run_queue.sh <name>      (runs the jobs in artifacts/<name>/jobs.txt)
# 4 workers (2 per GPU) pull jobs in order. Every job is resumable; a failed job is retried once.
# Experiment folders: main (RQ1/RQ2), strong_transfer, transfer_identity, probe_aware.
cd "$(dirname "$0")/.."
N=${1:?usage: scripts/run_queue.sh <name>}; Q=artifacts/$N
[ -f $Q/jobs.txt ] || { echo "no $Q/jobs.txt"; exit 1; }
[ -f $Q/.qpos ] || echo 0 > $Q/.qpos
pop() { flock $Q/.q.lock bash -c 'n=$(cat '$Q'/.qpos); echo $((n+1)) > '$Q'/.qpos; sed -n "$((n+1))p" '$Q'/jobs.txt'; }
worker() { export CUDA_VISIBLE_DEVICES=$1 PG_MEMFRAC=0.2
  while true; do cmd=$(pop); [ -z "$cmd" ] && break
    echo "$(date +%T) START $cmd" >> $Q/queue.log
    eval "$cmd" >> $Q/w$2.log 2>&1 || { sleep 60; eval "$cmd" >> $Q/w$2.log 2>&1; }
    echo "$(date +%T) END   ${cmd:60:90}" >> $Q/queue.log
  done; }
worker 0 a & worker 0 b & worker 1 c & worker 1 d &
wait; echo "$(date +%T) ALL DONE" >> $Q/queue.log

#!/bin/bash
# run_mllm.sh <hf id> <short> <maxlen> <mem>: all evaluation sets, small ones first. Finished sets are skipped, so a run that makes no
# progress for 10 minutes (vLLM occasionally hangs while starting) is stopped and started again, at most 5 times.
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1; unset OMP_NUM_THREADS
L=logs/r5/mllm_$2.log
for try in 1 2 3 4 5; do
  setsid python scripts/exp_mllm_vllm.py "$1" "$2" --sets wdstyle_pool,wikiart_heldout,mp100k_heldout --maxlen $3 --mem $4 > $L 2>&1 &
  P=$!
  while kill -0 $P 2>/dev/null; do sleep 20; if [ $(( $(date +%s) - $(stat -c %Y $L) )) -gt 600 ]; then echo "stalled, restart $try"; kill -TERM -- -$P; sleep 10; kill -KILL -- -$P 2>/dev/null; fi; done
  wait $P; r=$?; [ $r -eq 0 ] && break; cp $L $L.try$try; sleep 15
done
echo "$2 finished with $r"; grep -h unparsed $L

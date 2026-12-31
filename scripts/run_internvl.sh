#!/bin/bash
# InternVL3-38B: every image with one 448-pixel tile, then a random sample of 2,000 images per set with the authors' default of up to 12 tiles
# (all images with 12 tiles would take about 30 hours). Restarted at most 3 times; finished sets are skipped.
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1; unset OMP_NUM_THREADS
P=python; M=OpenGVLab/InternVL3-38B-hf; S=wdstyle_pool,wikiart_heldout,mp100k_heldout
run() { L=$1; shift; for t in 1 2 3; do $P scripts/exp_mllm_vllm.py $M "$@" > $L 2>&1 && return 0; cp $L $L.failed$t; sleep 20; done; return 1; }
run logs/r5/mllm_internvl3-38b.log internvl3-38b --sets $S --tiles 1 --maxlen 2048 --mem 0.91 || exit 1
run logs/r5/internvl_tiles12.log internvl3-38b_tiles12 --sets $S --tiles 12 --limit 2000 --maxlen 4096 --mem 0.90 || exit 2
grep -h "n=" logs/r5/mllm_internvl3-38b.log logs/r5/internvl_tiles12.log | grep "side 448"

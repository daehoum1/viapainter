#!/bin/sh
# WD-Style end to end: encode images, text banks, entity-level KB, experiments on all backbones, multimodal LLM.
cd .
TAGS="ViT-B-32_openai,ViT-B-32_metaclip_fullcc,EVA02-B-16_merged2b_s8b_b131k,ViT-B-16-SigLIP_webli,ViT-L-14_openai,SO400M-SigLIP-384"
python3 scripts/wdstyle_encode.py $TAGS || exit 1
for t in $(echo $TAGS | tr ',' ' '); do python3 -c "import sys; sys.path.insert(0,'src'); import textbank; print(textbank.build_wdstyle('$t'))" || exit 1; done
python3 scripts/build_entity_kb.py 'cache/textbank/wdstyle_*.npz' || exit 1
for t in $(echo $TAGS | tr ',' ' '); do python3 scripts/exp_wdstyle.py $t > logs/wdstyle_exp_$t.log 2>&1; done
python3 scripts/exp_mllm.py wdstyle > logs/mllm_wdstyle.log 2>&1
echo WDSTYLE_DONE

#!/usr/bin/env bash
# CP8c：插画 q01（约束提示）单题探针，测 repetition_penalty 1.1 / 1.2 能否打破重复循环并收尾
set -uo pipefail
POC=/root/rivermind-data/poc
TRAIN=$POC/train
OUT=$TRAIN/eval_cp8c
MODEL=$POC/glm-4.6v-flash
ADAPTER=$TRAIN/out_full4096/epoch1
HERE=$TRAIN/cp8b_eval_bundle
mkdir -p "$OUT"
for RP in 1.1 1.2; do
  USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
    --model "$MODEL" --adapter "$ADAPTER" --bank "$HERE/q01c.jsonl" \
    --out "$OUT/q01_rp${RP}.json" --max-new-tokens 4096 --repetition-penalty "$RP" --no-resume \
    > "$OUT/q01_rp${RP}.log" 2>&1
done
echo "== DONE ==" > "$OUT/DONE.txt"

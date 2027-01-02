#!/usr/bin/env bash
# CP8d：原题面（18 题：插画 12 + 规格 6）× 基座/adapter，重复惩罚 1.1，max_new_tokens=4096
# 目的：验证「重复惩罚」能否在不改题面的前提下让插画收尾，并给两模型同口径的配对结果
set -uo pipefail
POC=/root/rivermind-data/poc
TRAIN=$POC/train
OUT=$TRAIN/eval_cp8d
MODEL=$POC/glm-4.6v-flash
ADAPTER=$TRAIN/out_full4096/epoch1
EVAL=$TRAIN/cp8b_eval_bundle/eval_bank.py
BANK=$TRAIN/cp8_eval_bundle/cp8_bank_18.jsonl
mkdir -p "$OUT"

USE_HUB_KERNELS=NO python -u "$EVAL" --model "$MODEL" --adapter none --bank "$BANK" \
  --out "$OUT/rp11_base.json" --max-new-tokens 4096 --repetition-penalty 1.1 --no-resume \
  > "$OUT/rp11_base.log" 2>&1

USE_HUB_KERNELS=NO python -u "$EVAL" --model "$MODEL" --adapter "$ADAPTER" --bank "$BANK" \
  --out "$OUT/rp11_adapter.json" --max-new-tokens 4096 --repetition-penalty 1.1 --no-resume \
  > "$OUT/rp11_adapter.log" 2>&1

echo "== DONE ==" > "$OUT/DONE.txt"

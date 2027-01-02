#!/bin/bash
# CP8e: 等 v2clean 2 轮训练落盘，然后自动跑 18 题配对复测（rp=1.1, 4096）
set -u
cd /root/rivermind-data/poc/train || exit 1
CKPT=out_v2clean_e2/epoch2
OUT=eval_cp8e
mkdir -p "$OUT"
echo "WAITING_EPOCH2 $(date -u +%F_%T)" > "$OUT/state.txt"

for i in $(seq 1 600); do
  if [ -f "$CKPT/adapter_config.json" ] && ! pgrep -f "train_mini_qlora[.]py" >/dev/null; then
    break
  fi
  sleep 30
done

if [ ! -f "$CKPT/adapter_config.json" ]; then
  echo "TRAIN_NOT_DONE_TIMEOUT $(date -u +%F_%T)" >> "$OUT/state.txt"
  exit 1
fi
if ! pgrep -f "train_mini_qlora[.]py" >/dev/null; then
  echo "TRAIN_DONE $(date -u +%F_%T)" >> "$OUT/state.txt"
else
  echo "TRAIN_STILL_RUNNING_AFTER_CKPT $(date -u +%F_%T)" >> "$OUT/state.txt"
  exit 1
fi

USE_HUB_KERNELS=NO python -u cp8b_eval_bundle/eval_bank.py \
  --model /root/rivermind-data/poc/glm-4.6v-flash \
  --adapter "/root/rivermind-data/poc/train/$CKPT" \
  --bank cp8_eval_bundle/cp8_bank_18.jsonl \
  --out "$OUT/rp11_adapter_v2clean.json" \
  --max-new-tokens 4096 --repetition-penalty 1.1 --no-resume > "$OUT/run.log" 2>&1
echo "EVAL_DONE $(date -u +%F_%T)" >> "$OUT/state.txt"

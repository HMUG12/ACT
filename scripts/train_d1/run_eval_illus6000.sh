#!/usr/bin/env bash
# CP7 补充实验：A_svg_illustration 12 题，max_new_tokens=6000（基座 + adapter），主结果不受影响
set -uo pipefail
POC=${POC:-/root/rivermind-data/poc}
TRAIN=${TRAIN:-$POC/train}
OUT=${OUT:-$TRAIN/eval_cp7}
MODEL=${MODEL:-$POC/glm-4.6v-flash}
ADAPTER=${ADAPTER:-$TRAIN/out_full4096/epoch1}
HERE=$(cd "$(dirname "$0")" && pwd)
BANK=${BANK:-$HERE/cp7_illus12.jsonl}
MAXNEW=${MAXNEW:-6000}
mkdir -p "$OUT"
[ -f "$BANK" ] || { echo "缺少题库: $BANK"; exit 1; }
echo "HERE=$HERE BANK=$BANK ($(wc -l < "$BANK") 行) MAXNEW=$MAXNEW"

USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
  --model "$MODEL" --adapter none --bank "$BANK" \
  --out "$OUT/eval_bank_illus_base${MAXNEW}.json" --max-new-tokens "$MAXNEW" --no-resume \
  2>&1 | tee "$OUT/eval_bank_illus_base${MAXNEW}.log"
[ -s "$OUT/eval_bank_illus_base${MAXNEW}.json" ] || { echo "base 失败"; exit 1; }

USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
  --model "$MODEL" --adapter "$ADAPTER" --bank "$BANK" \
  --out "$OUT/eval_bank_illus_adapter${MAXNEW}.json" --max-new-tokens "$MAXNEW" --no-resume \
  2>&1 | tee "$OUT/eval_bank_illus_adapter${MAXNEW}.log"
[ -s "$OUT/eval_bank_illus_adapter${MAXNEW}.json" ] || { echo "adapter 失败"; exit 1; }

echo "== DONE =="
ls -la "$OUT"/eval_bank_illus_*.json
#!/usr/bin/env bash
# CP8 尺子复测：A_svg_illustration 12 题 + E_spec 6 题，max_new_tokens=8192（基座 + adapter）
# 目的：上一次 3000/6000 预算下插画 24/24 截断、E_spec adapter 2 题截断，这次给足 8192 看真实能力。
set -uo pipefail
POC=${POC:-/root/rivermind-data/poc}
TRAIN=${TRAIN:-$POC/train}
OUT=${OUT:-$TRAIN/eval_cp8}
MODEL=${MODEL:-$POC/glm-4.6v-flash}
ADAPTER=${ADAPTER:-$TRAIN/out_full4096/epoch1}
HERE=$(cd "$(dirname "$0")" && pwd)
BANK=${BANK:-$HERE/cp8_bank_18.jsonl}
MAXNEW=${MAXNEW:-8192}
mkdir -p "$OUT"
[ -f "$BANK" ] || { echo "缺少题库: $BANK"; exit 1; }
[ -d "$MODEL" ] || { echo "缺少模型: $MODEL"; exit 1; }
[ -d "$ADAPTER" ] || { echo "缺少 adapter: $ADAPTER"; exit 1; }
echo "HERE=$HERE BANK=$BANK ($(wc -l < "$BANK") 行) MAXNEW=$MAXNEW MODEL=$MODEL ADAPTER=$ADAPTER"

USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
  --model "$MODEL" --adapter none --bank "$BANK" \
  --out "$OUT/eval_bank_cp8_base.json" --max-new-tokens "$MAXNEW" --no-resume \
  2>&1 | tee "$OUT/eval_bank_cp8_base.log"
[ -s "$OUT/eval_bank_cp8_base.json" ] || { echo "base 失败"; exit 1; }

USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
  --model "$MODEL" --adapter "$ADAPTER" --bank "$BANK" \
  --out "$OUT/eval_bank_cp8_adapter.json" --max-new-tokens "$MAXNEW" --no-resume \
  2>&1 | tee "$OUT/eval_bank_cp8_adapter.log"
[ -s "$OUT/eval_bank_cp8_adapter.json" ] || { echo "adapter 失败"; exit 1; }

echo "== DONE =="
ls -la "$OUT"/eval_bank_cp8_*.json

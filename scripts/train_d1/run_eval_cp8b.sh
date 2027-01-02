#!/usr/bin/env bash
# CP8b：① 补齐 E_spec 6 题 adapter 结果（8192 预算）；② 插画约束提示探针（q01-q06，6144 预算，无重复惩罚）
set -uo pipefail
POC=${POC:-/root/rivermind-data/poc}
TRAIN=${TRAIN:-$POC/train}
OUT=${OUT:-$TRAIN/eval_cp8b}
MODEL=${MODEL:-$POC/glm-4.6v-flash}
ADAPTER=${ADAPTER:-$TRAIN/out_full4096/epoch1}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
  --model "$MODEL" --adapter "$ADAPTER" --bank "$HERE/cp8b_spec6.jsonl" \
  --out "$OUT/spec6_adapter.json" --max-new-tokens 8192 --no-resume \
  2>&1 | tee "$OUT/spec6_adapter.log"

USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
  --model "$MODEL" --adapter "$ADAPTER" --bank "$HERE/cp8b_illus6_constrained.jsonl" \
  --out "$OUT/illus6c_adapter.json" --max-new-tokens 6144 --no-resume \
  2>&1 | tee "$OUT/illus6c_adapter.log"

echo "== DONE =="
ls -la "$OUT"/*.json

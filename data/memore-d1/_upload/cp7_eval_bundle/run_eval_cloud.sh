#!/usr/bin/env bash
# CP7 路线 C：云端 48 题双模型评测（基座 + 现有 adapter），一次跑完
# 用法（云端，脚本与 eval_bank.py / question_bank_v1.jsonl 同目录）：
#   MODEL=/root/rivermind-data/poc/glm-4.6v-flash \
#   ADAPTER=/root/rivermind-data/poc/train/out_full4096/epoch1 \
#   bash run_eval_cloud.sh
# 产出：eval_bank_base.json / eval_bank_adapter.json（拉回本地后跑 score_eval_bank.py + eval_stats.py）
set -uo pipefail

MODEL=${MODEL:-/root/rivermind-data/poc/glm-4.6v-flash}
ADAPTER=${ADAPTER:-/root/rivermind-data/poc/train/out_full4096/epoch1}
OUTDIR=${OUTDIR:-/root/rivermind-data/poc/train/eval_cp7}
MAXNEW=${MAXNEW:-3000}
HERE=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$OUTDIR"
BANK=${BANK:-$HERE/question_bank_v1.jsonl}
[ -f "$BANK" ] || { echo "缺少题库: $BANK"; exit 1; }
[ -d "$MODEL" ] || { echo "缺少基座目录: $MODEL"; exit 1; }
[ -d "$ADAPTER" ] || { echo "缺少 adapter 目录: $ADAPTER （如未上传，先上传 out_full4096/epoch1）"; exit 1; }
echo "HERE=$HERE"; echo "MODEL=$MODEL"; echo "ADAPTER=$ADAPTER"; echo "OUTDIR=$OUTDIR"; echo "BANK=$BANK ($(wc -l < "$BANK") 行)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || true

echo "== [1/2] 基座 =="
USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
  --model "$MODEL" --adapter none --bank "$BANK" \
  --out "$OUTDIR/eval_bank_base.json" --max-new-tokens "$MAXNEW" 2>&1 | tee "$OUTDIR/eval_bank_base.log"
[ -s "$OUTDIR/eval_bank_base.json" ] || { echo "基座评测失败，见 $OUTDIR/eval_bank_base.log"; exit 1; }

echo "== [2/2] adapter =="
USE_HUB_KERNELS=NO python -u "$HERE/eval_bank.py" \
  --model "$MODEL" --adapter "$ADAPTER" --bank "$BANK" \
  --out "$OUTDIR/eval_bank_adapter.json" --max-new-tokens "$MAXNEW" 2>&1 | tee "$OUTDIR/eval_bank_adapter.log"
[ -s "$OUTDIR/eval_bank_adapter.json" ] || { echo "adapter 评测失败，见 $OUTDIR/eval_bank_adapter.log"; exit 1; }

echo "== 完成，产物 =="
ls -la "$OUTDIR"/eval_bank_*.json
python - "$OUTDIR" <<'PY' 2>/dev/null || true
import json, glob, os, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "eval_bank_*.json"))):
    d = json.load(open(p, encoding="utf-8"))
    rs = d.get("results", [])
    print(os.path.basename(p), "n=%d truncated=%d" % (len(rs), sum(1 for r in rs if r.get("truncated"))))
PY

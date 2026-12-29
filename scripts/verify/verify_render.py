#!/usr/bin/env python
"""verify_render.py — 兼容入口（口径文档 §2.1 引用的路径名 scripts/verify_render.py）

实现全部在 scripts/verify/ 下：
    run_verify.py   CLI 主入口（渲染 → 4 项 Gate → JSON 报告）
    render.py       headless 渲染 + 确定性时间轴
    metrics.py      Gate 指标纯函数

两种调用方式等价：
    python scripts/verify/run_verify.py  --input demo.svg --out out/demo
    python scripts/verify/verify_render.py --input demo.svg --out out/demo

若口径文档最终冻结为 ``scripts/verify_render.py``，本文件即为稳定引用点；
若冻结为 ``scripts/verify/run_verify.py``，本文件可安全删除（无反向依赖）。
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from run_verify import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

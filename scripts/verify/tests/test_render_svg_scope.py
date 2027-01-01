"""tests/test_render_svg_scope.py — SVG 根视口不得把越界元素洗成「裁剪内」的回归测试

需要 playwright + chromium；缺失时整类 skip，不阻塞纯函数单测。

    python -m unittest scripts/verify/tests/test_render_svg_scope.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_VERIFY_DIR = os.path.dirname(_HERE)
_SCRIPTS_DIR = os.path.dirname(_VERIFY_DIR)
for p in (_VERIFY_DIR, _SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

try:  # noqa: SIM105
    import playwright  # noqa: F401
    _HAS_PW = True
except Exception:  # noqa: BLE001
    _HAS_PW = False


def _verify_svg(svg_text: str):
    import run_verify as rv

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = (td / "a.svg").resolve()
        src.write_text(svg_text, encoding="utf-8")
        return rv.verify_artifact(
            str(src), str((td / "v").resolve()), frames=1, write_report=False
        )


@unittest.skipUnless(_HAS_PW, "playwright 未安装，跳过浏览器回归测试")
class SvgRootViewportScopeTest(unittest.TestCase):
    def test_out_of_viewbox_svg_element_is_hard_off_canvas(self) -> None:
        # 实测漏判：viewBox 高 300，元素 y=880 —— 旧实现把根 svg 自身视口当裁剪盒，
        # clipped_off_canvas=1、off_canvas=0，整体 usable=True。修复后必须 hard fail。
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300" '
            'width="300" height="300">'
            '<rect x="10" y="10" width="120" height="80" fill="#3366cc"/>'
            '<rect x="10" y="880" width="40" height="40" fill="red"/></svg>'
        )
        rep = _verify_svg(svg)
        v = rep.get("verdict") or {}
        self.assertNotEqual(v.get("status"), "environment_error", rep.get("error"))
        self.assertFalse(v.get("usable_for_training"), v)
        self.assertIn("layout_violation", v.get("failed_gates") or [])

    def test_in_bounds_svg_still_passes(self) -> None:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300" '
            'width="300" height="300">'
            '<rect x="10" y="10" width="120" height="80" fill="#3366cc"/>'
            '<circle cx="200" cy="160" r="40" fill="#ffaa00"/></svg>'
        )
        rep = _verify_svg(svg)
        v = rep.get("verdict") or {}
        self.assertTrue(v.get("usable_for_training"), v)


if __name__ == "__main__":
    unittest.main(verbosity=2)

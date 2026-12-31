"""tests/test_metrics.py — metrics.py 纯函数单测（不需要浏览器，可离线跑）

    python -m unittest discover -s scripts/verify/tests -p "test_*.py" -v

用合成 PNG 覆盖 Gate 判定的边界：严格 0 容差、0.1% seek 容差、越界 1px 容差、
裁剪内越界记 informational、动画活性三态（N/A / PASS / FAIL）。
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_VERIFY_DIR = os.path.dirname(_HERE)
if _VERIFY_DIR not in sys.path:
    sys.path.insert(0, _VERIFY_DIR)

import metrics as M  # noqa: E402
from PIL import Image  # noqa: E402


def _write_png(path: str, size=(200, 100), color=(255, 255, 255), box=None, box_color=(255, 0, 0)) -> str:
    """生成测试 PNG：底色 color（默认纯白=空白画面），可选在 box=(x0,y0,x1,y1) 涂 box_color。"""
    im = Image.new("RGB", size, color)
    if box:
        for x in range(box[0], box[2]):
            for y in range(box[1], box[3]):
                im.putpixel((x, y), box_color)
    im.save(path)
    return path


class TestPixelLevel(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="verify_metrics_")

    def p(self, name: str) -> str:
        return os.path.join(self.tmp, name)

    def test_blank_detection(self) -> None:
        blank = _write_png(self.p("blank.png"))
        st = M.blank_stats(blank)
        self.assertEqual(st["nonwhite_pixels"], 0)
        self.assertTrue(st["blank"])

        content = _write_png(self.p("content.png"), box=(10, 10, 30, 30))
        st2 = M.blank_stats(content)
        self.assertGreater(st2["nonwhite_ratio"], 0.005)
        self.assertFalse(st2["blank"])

    def test_rgba_transparent_composited_on_white(self) -> None:
        """透明背景 SVG 截图必须与白底等价，否则帧确定性会被误杀。"""
        tp = self.p("trans.png")
        Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(tp)
        st = M.blank_stats(tp)
        self.assertEqual(st["nonwhite_pixels"], 0)

    def test_pixel_diff_strict(self) -> None:
        a = _write_png(self.p("a.png"), box=(0, 0, 10, 10))
        b = _write_png(self.p("a2.png"), box=(0, 0, 10, 10))
        d = M.pixel_diff(a, b)
        self.assertTrue(d["identical"])
        self.assertEqual(d["diff_pixels"], 0)

        c = _write_png(self.p("c.png"), box=(0, 0, 10, 11))  # 多 10 个像素
        d2 = M.pixel_diff(a, c)
        self.assertFalse(d2["identical"])
        self.assertEqual(d2["diff_pixels"], 10)
        self.assertGreater(d2["max_abs_diff"], 0)

    def test_pixel_diff_shape_mismatch(self) -> None:
        a = _write_png(self.p("s1.png"), size=(100, 100))
        b = _write_png(self.p("s2.png"), size=(120, 100))
        d = M.pixel_diff(a, b)
        self.assertTrue(d["shape_mismatch"])
        self.assertFalse(d["identical"])
        self.assertEqual(d["diff_ratio"], 1.0)


class TestGateMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="verify_gates_")
        self.frame = _write_png(os.path.join(self.tmp, "f.png"), box=(5, 5, 40, 40))

    def p(self, name: str) -> str:
        return os.path.join(self.tmp, name)

    # ---- 指标 1 ---------------------------------------------------------- #
    def test_render_success_passes(self) -> None:
        r = M.check_render_success({}, [self.frame])
        self.assertTrue(r["passed"], r["detail"]["reasons"])

    def test_render_success_fails_on_js_error(self) -> None:
        r = M.check_render_success({"page_errors": ["TypeError: x is not a function"]}, [self.frame])
        self.assertFalse(r["passed"])

    def test_render_success_fails_on_console_error(self) -> None:
        r = M.check_render_success({"console_errors": ["uncaught"]}, [self.frame])
        self.assertFalse(r["passed"])

    def test_render_success_fails_on_blank_frame(self) -> None:
        blank = _write_png(self.p("blank.png"))
        r = M.check_render_success({}, [blank])
        self.assertFalse(r["passed"])
        self.assertTrue(any("blank_frame" in x for x in r["detail"]["reasons"]))

    def test_render_success_allows_blank_last_frame_only_when_multiple_frames(self) -> None:
        content = _write_png(self.p("content.png"), box=(0, 0, 30, 30))
        blank = _write_png(self.p("blank.png"))
        r = M.check_render_success({}, [content, blank])
        self.assertTrue(r["passed"], r["detail"])
        self.assertTrue(r["detail"]["last_frame_blank_info"])

    def test_render_success_fails_on_blank_first_frame(self) -> None:
        content = _write_png(self.p("content.png"), box=(0, 0, 30, 30))
        blank = _write_png(self.p("blank.png"))
        r = M.check_render_success({}, [blank, content])
        self.assertFalse(r["passed"])
        self.assertTrue(any("blank_frame" in x for x in r["detail"]["reasons"]))

    def test_render_success_fails_without_frames(self) -> None:
        r = M.check_render_success({}, [])
        self.assertFalse(r["passed"])

    # ---- 指标 2 ---------------------------------------------------------- #
    def test_determinism_exact(self) -> None:
        a = _write_png(self.p("d1.png"), box=(0, 0, 30, 30))
        b = _write_png(self.p("d2.png"), box=(0, 0, 30, 30))
        r = M.check_frame_determinism([a], [b])
        self.assertTrue(r["passed"])

    def test_determinism_single_pixel_差异即失败(self) -> None:
        a = _write_png(self.p("e1.png"), box=(0, 0, 30, 30))
        b = _write_png(self.p("e2.png"), box=(0, 0, 30, 30), box_color=(254, 0, 0))
        r = M.check_frame_determinism([a], [b])
        self.assertFalse(r["passed"], "口径 §2.2：pixel diff 必须严格为 0，无容差")
        self.assertEqual(r["detail"]["worst_diff_pixels"], 900)

    def test_determinism_pair_count_mismatch(self) -> None:
        a = _write_png(self.p("m1.png"))
        b = _write_png(self.p("m2.png"))
        r = M.check_frame_determinism([a, b], [a])
        self.assertFalse(r["passed"])

    # ---- 指标 3 ---------------------------------------------------------- #
    def test_seek_within_tolerance(self) -> None:
        """0.1% 容差：200x100=20000 像素，允许最多 20 个像素不同。"""
        a = _write_png(self.p("k1.png"), size=(200, 100))
        b = _write_png(self.p("k2.png"), size=(200, 100), box=(0, 0, 10, 1))  # 10 px，0.05%
        r = M.check_seek_consistency([a], [b])
        self.assertTrue(r["passed"], r["detail"])

    def test_seek_exceeds_tolerance(self) -> None:
        a = _write_png(self.p("k3.png"), size=(200, 100))
        b = _write_png(self.p("k4.png"), size=(200, 100), box=(0, 0, 100, 1))  # 100 px = 0.5%
        r = M.check_seek_consistency([a], [b])
        self.assertFalse(r["passed"])

    def test_seek_not_applicable(self) -> None:
        r = M.check_seek_consistency([], [])
        self.assertIsNone(r["passed"])

    # ---- 指标 7 ---------------------------------------------------------- #
    def test_layout_off_canvas(self) -> None:
        els = [
            {"tag": "div", "selector": "div.ok", "text": "正常", "is_text": True,
             "clipped": False, "rect": [10, 10, 110, 40]},
            {"tag": "div", "selector": "div.bad", "text": "越界", "is_text": True,
             "clipped": False, "rect": [720, 180, 980, 300]},
        ]
        r = M.check_layout_violation(els, {"x0": 0, "y0": 0, "x1": 800, "y1": 600})
        self.assertFalse(r["passed"])
        self.assertEqual(r["detail"]["off_canvas_count"], 1)
        self.assertEqual(r["detail"]["off_canvas"][0]["selector"], "div.bad")
        self.assertEqual(r["detail"]["off_canvas"][0]["overflow_px"], 180.0)

    def test_layout_text_overlap(self) -> None:
        els = [
            {"tag": "text", "selector": "text.a", "text": "AAAA", "is_text": True,
             "clipped": False, "rect": [0, 0, 100, 20]},
            {"tag": "text", "selector": "text.b", "text": "BBBB", "is_text": True,
             "clipped": False, "rect": [50, 5, 150, 25]},
        ]
        r = M.check_layout_violation(els, {"x0": 0, "y0": 0, "x1": 800, "y1": 600})
        self.assertFalse(r["passed"])
        self.assertEqual(r["detail"]["overlap_count"], 1)

    def test_layout_tiny_overlap_below_threshold(self) -> None:
        els = [
            {"tag": "text", "selector": "text.a", "text": "A", "is_text": True,
             "clipped": False, "rect": [0, 0, 100, 20]},
            {"tag": "text", "selector": "text.b", "text": "B", "is_text": True,
             "clipped": False, "rect": [98, 0, 198, 20]},  # 交叠 2x20=40，占 2000 的 2%
        ]
        r = M.check_layout_violation(els, {"x0": 0, "y0": 0, "x1": 800, "y1": 600})
        self.assertTrue(r["passed"], r["detail"])

    def test_layout_clipped_off_canvas_is_informational(self) -> None:
        els = [
            {"tag": "circle", "selector": "circle.c", "text": "", "is_text": False,
             "clipped": True, "rect": [-200, 0, 300, 100]},
        ]
        r = M.check_layout_violation(els, {"x0": 0, "y0": 0, "x1": 800, "y1": 600})
        self.assertTrue(r["passed"], "口径 §2.7：裁剪后不可见不算违例")
        self.assertEqual(r["detail"]["clipped_off_canvas_count"], 1)

        r2 = M.check_layout_violation(
            els, {"x0": 0, "y0": 0, "x1": 800, "y1": 600}, include_clipped=True
        )
        self.assertFalse(r2["passed"])

    # ---- 动画活性 -------------------------------------------------------- #
    def test_animation_activity_not_applicable_for_static(self) -> None:
        r = M.check_animation_activity([self.frame], claims_animation=False)
        self.assertIsNone(r["passed"])

    def test_animation_activity_fails_when_frames_identical(self) -> None:
        a = _write_png(self.p("n1.png"), box=(0, 0, 30, 30))
        b = _write_png(self.p("n2.png"), box=(0, 0, 30, 30))
        c = _write_png(self.p("n3.png"), box=(0, 0, 30, 30))
        r = M.check_animation_activity([a, b, c], claims_animation=True)
        self.assertFalse(r["passed"])
        self.assertEqual(r["detail"]["moving_pairs"], 0)

    def test_animation_activity_passes_when_frames_move(self) -> None:
        a = _write_png(self.p("g1.png"), box=(0, 0, 30, 30))
        b = _write_png(self.p("g2.png"), box=(10, 0, 40, 30))
        r = M.check_animation_activity([a, b], claims_animation=True)
        self.assertTrue(r["passed"])
        self.assertEqual(r["detail"]["moving_pairs"], 1)

    def test_animation_activity_fails_when_never_materialized(self) -> None:
        r = M.check_animation_activity([self.frame], claims_animation=True)
        self.assertFalse(r["passed"], "声明了动画却只有一个可渲染帧 = 动画没跑起来")

    def test_code_complete_rejects_truncated_html_fragment_even_when_wrapped(self) -> None:
        raw = '<div class="card"><h1>Title</h1><p>truncated'
        wrapped = '<!doctype html><html><body>' + raw + '</body></html>'
        r = M.check_code_complete(wrapped, raw_output=raw, kind="html")
        self.assertFalse(r["passed"])
        self.assertTrue(any("片段标签未闭合" in x for x in r["detail"]["reasons"]))

    def test_code_complete_accepts_balanced_html_fragment(self) -> None:
        raw = '<div class="card"><h1>Title</h1><p>complete</p></div>'
        wrapped = '<!doctype html><html><body>' + raw + '</body></html>'
        r = M.check_code_complete(wrapped, raw_output=raw, kind="html")
        self.assertTrue(r["passed"], r["detail"])

    def test_code_complete_rejects_truncated_fenced_html(self) -> None:
        raw = '```html\n<div><h1>Title</h1><p>truncated'
        wrapped = '<!doctype html><html><body><div><h1>Title</h1><p>truncated</body></html>'
        r = M.check_code_complete(wrapped, raw_output=raw, kind="html")
        self.assertFalse(r["passed"])

    def test_value_to_score(self) -> None:
        self.assertEqual(M.value_to_score(0.5, 0.0, 1.0), 50.0)
        self.assertEqual(M.value_to_score(2.0, 0.0, 1.0), 100.0)
        self.assertEqual(M.value_to_score(-1.0, 0.0, 1.0), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

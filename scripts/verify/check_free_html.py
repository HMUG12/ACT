"""自由提示词网页产物质检（P0-1）：一条命令给任意单文件 HTML 跑 6 项自动检查。

检查项（与 2027-01-02 人工核实的 6 类问题一一对应）：
  1. closed                  HTML 完整闭合（<!DOCTYPE>/<html>…</html>/<body>…</body>）
  2. self_contained          无外部资源引用（link/script/img/iframe/source/video/audio 的 src/href、CSS url(http…)、@import）
  3. has_animation           有动画代码（@keyframes / animation: / <animate…> / requestAnimationFrame / canvas）
  4. no_runtime_errors       无头浏览器加载 + 点击页面内所有锚点链接，无 console error / pageerror / 资源加载失败
  5. no_horizontal_overflow  1280 / 768 / 390 三个宽度下 scrollWidth <= innerWidth
  6. a11y_basics             html[lang]、<title>、viewport、唯一 h1、<main>、标题层级不跳级、图片 alt、链接/按钮有可读文本

用法：
  python scripts/verify/check_free_html.py path/to/page.html [--json out.json]

退出码：0 = 6 项全过；1 = 有未过项（详情打印）；2 = 环境/参数问题。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

WIDTHS = (1280, 768, 390)

EXT_RESOURCE_PATTERNS = [
    ("link[href]", re.compile(r"<link\b[^>]*\bhref\s*=\s*['\"]\s*(https?:)?//", re.I)),
    ("script[src]", re.compile(r"<script\b[^>]*\bsrc\s*=\s*['\"]\s*(https?:)?//", re.I)),
    ("img[src]", re.compile(r"<img\b[^>]*\bsrc\s*=\s*['\"]\s*(https?:)?//", re.I)),
    ("iframe[src]", re.compile(r"<iframe\b[^>]*\bsrc\s*=\s*['\"]\s*(https?:)?//", re.I)),
    ("media[src]", re.compile(r"<(?:source|video|audio)\b[^>]*\bsrc\s*=\s*['\"]\s*(https?:)?//", re.I)),
    ("css url()", re.compile(r"url\(\s*['\"]?\s*(https?:)?//", re.I)),
    ("css @import", re.compile(r"@import\s+(?:url\()?\s*['\"]?\s*(https?:)?//", re.I)),
]

ANIM_PATTERNS = [
    ("@keyframes", re.compile(r"@(?:-webkit-)?keyframes\b", re.I)),
    ("animation:", re.compile(r"\banimation(?:-name)?\s*:", re.I)),
    ("SMIL <animate>", re.compile(r"<animate(?:Transform|Motion)?\b", re.I)),
    ("requestAnimationFrame", re.compile(r"requestAnimationFrame\s*\(")),
    ("canvas", re.compile(r"<canvas\b", re.I)),
    ("setInterval", re.compile(r"setInterval\s*\(")),
]

A11Y_JS = r"""
() => {
  const fails = [];
  const html = document.documentElement;
  if (!html.getAttribute('lang')) fails.push('html 缺少 lang 属性');
  const title = document.title || '';
  if (!title.trim()) fails.push('缺少非空 <title>');
  if (!document.querySelector('meta[name="viewport"]')) fails.push('缺少 viewport meta');
  const h1s = document.querySelectorAll('h1');
  if (h1s.length !== 1) fails.push(`h1 数量=${h1s.length}（应为 1）`);
  if (!document.querySelector('main, [role="main"]')) fails.push('缺少 <main>');
  const hs = [...document.querySelectorAll('h1,h2,h3,h4,h5,h6')].map(e => +e.tagName[1]);
  let prev = 0;
  for (const lv of hs) {
    if (prev && lv > prev + 1) { fails.push(`标题跳级 h${prev}→h${lv}`); break; }
    prev = lv;
  }
  const imgs = [...document.querySelectorAll('img')].filter(i => !i.hasAttribute('alt'));
  if (imgs.length) fails.push(`${imgs.length} 张图片缺 alt`);
  const nameless = [...document.querySelectorAll('a, button')].filter(el => {
    const t = (el.innerText || '').trim();
    const aria = el.getAttribute('aria-label') || el.getAttribute('title') || '';
    const imgalt = [...el.querySelectorAll('img')].some(im => (im.getAttribute('alt') || '').trim());
    const svgTitle = el.querySelector('svg title');
    return !t && !aria.trim() && !imgalt && !svgTitle;
  });
  if (nameless.length) fails.push(`${nameless.length} 个链接/按钮无可读名称`);
  return {
    fails,
    counts: { h1: h1s.length, main: !!document.querySelector('main, [role="main"]'), headings: hs, nameless: nameless.length }
  };
}
"""


def check_closed(src: str) -> dict:
    s = src.strip().lower()
    missing = []
    if not (s.startswith("<!doctype html") or s.startswith("<html")):
        missing.append("开头不是 <!DOCTYPE html>/<html>")
    for tag in ("<html", "</html>", "<head>", "</head>", "<body", "</body>"):
        if tag not in s:
            missing.append(f"缺少 {tag}")
    if not s.endswith("</html>"):
        missing.append("结尾不是 </html>")
    return {"passed": not missing, "detail": {"missing": missing, "chars": len(src)}}


def check_external_resources(src: str) -> dict:
    hits = []
    for name, rx in EXT_RESOURCE_PATTERNS:
        for m in rx.finditer(src):
            seg = src[m.start(): m.start() + 120].split("\n")[0]
            hits.append({"type": name, "snippet": seg.strip()[:120]})
    return {"passed": not hits, "detail": {"external_refs": len(hits), "hits": hits[:10]}}


def check_anim_source(src: str) -> dict:
    found = {name: len(rx.findall(src)) for name, rx in ANIM_PATTERNS}
    found = {k: v for k, v in found.items() if v}
    return {"passed": bool(found), "detail": {"signals": found}}


def run_browser_checks(html_path: Path) -> dict:
    from playwright.sync_api import sync_playwright

    url = html_path.resolve().as_uri()
    errors: list[str] = []
    overflow: list[dict] = []
    a11y: dict = {}
    animations_live = None

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTHS[0], "height": 800})
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text[:160]}") if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {str(e)[:160]}"))
        page.on("requestfailed", lambda r: errors.append(f"requestfailed: {r.url[:120]}"))
        page.goto(url, wait_until="load")
        page.wait_for_timeout(500)

        # 点击所有 # 锚点与页内锚点，抓运行时异常（原版 href="#" 就是这里炸的）
        anchors = page.evaluate(
            "() => [...document.querySelectorAll('a[href^=\"#\"]')].map(a => a.getAttribute('href'))"
        )
        for href in anchors[:12]:
            try:
                page.evaluate(
                    "(href) => { const el = [...document.querySelectorAll('a')].find(a => a.getAttribute('href') === href); if (el) el.click(); }",
                    href,
                )
                page.wait_for_timeout(60)
            except Exception as e:  # noqa: BLE001
                errors.append(f"click {href}: {str(e)[:120]}")
        page.wait_for_timeout(200)

        animations_live = page.evaluate(
            "() => (document.getAnimations ? document.getAnimations().length : -1)"
        )
        a11y = page.evaluate(A11Y_JS)

        for w in WIDTHS:
            page.set_viewport_size({"width": w, "height": 800})
            page.wait_for_timeout(250)
            m = page.evaluate(
                "() => ({sw: document.documentElement.scrollWidth, iw: window.innerWidth, "
                "bsw: document.body ? document.body.scrollWidth : 0, "
                "hidden: getComputedStyle(document.body).overflowX === 'hidden'})"
            )
            overflow.append({"width": w, **m, "ok": m["sw"] <= m["iw"] + 1})
        browser.close()

    return {
        "errors": errors,
        "overflow": overflow,
        "a11y": a11y,
        "animations_live": animations_live,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("html")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    p = Path(a.html)
    if not p.exists():
        print(f"NOT FOUND: {p}")
        return 2
    src = p.read_text(encoding="utf-8")

    c1 = check_closed(src)
    c2 = check_external_resources(src)
    c3 = check_anim_source(src)
    try:
        br = run_browser_checks(p)
    except Exception as e:  # noqa: BLE001
        print(f"环境错误（playwright 不可用？）: {e}")
        return 2

    c4 = {"passed": not br["errors"], "detail": {"errors": br["errors"][:10], "n_errors": len(br["errors"])}}
    bad_ov = [o for o in br["overflow"] if not o["ok"]]
    c5 = {
        "passed": not bad_ov,
        "detail": {
            "widths": [{"w": o["width"], "scrollWidth": o["sw"], "innerWidth": o["iw"], "ok": o["ok"]} for o in br["overflow"]],
            "hidden_overflow_x_masked": any(o["hidden"] for o in br["overflow"]),
        },
    }
    c6 = {"passed": not br["a11y"]["fails"], "detail": {"fails": br["a11y"]["fails"], **br["a11y"]["counts"]}}

    checks = {
        "closed": c1,
        "self_contained": c2,
        "has_animation": c3,
        "no_runtime_errors": c4,
        "no_horizontal_overflow": c5,
        "a11y_basics": c6,
    }
    n_pass = sum(1 for v in checks.values() if v["passed"])
    print(f"== {p.name} ==  {n_pass}/6 passed   (live animations: {br['animations_live']})")
    for k, v in checks.items():
        mark = "PASS" if v["passed"] else "FAIL"
        d = json.dumps(v["detail"], ensure_ascii=False)[:220]
        print(f"  [{mark}] {k:22s} {d}")

    if a.json:
        out = {"file": str(p), "passed": n_pass, "total": 6,
               "live_animations": br["animations_live"], "checks": checks}
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  json -> {a.json}")
    return 0 if n_pass == 6 else 1


if __name__ == "__main__":
    sys.exit(main())

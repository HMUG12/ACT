"""render.py — 确定性时间轴 headless 渲染入口（CP2 / T2.1）

职责：把 SVG / HTML 产物在 Chromium headless 中渲染成 PNG 序列，并保证**可复现**。

三条渲染路径（``--timeline auto`` 自动选择，优先级自上而下）：
  1. ``renderAt``：页面导出 ``window.renderAt(t)``（确定性时间轴契约，口径 §2.2/§2.3 要求的接口），
     逐帧直接调用；GSAP 场景同时暂停 ``gsap.ticker`` / ``gsap.globalTimeline`` 防真实时钟渗入。
  2. ``waapi``：页面无 ``renderAt`` 但有 CSS 动画 / Web Animations，则逐个 ``pause()`` 后设
     ``currentTime``（时间轴由我们掌握，不再由真实时钟驱动）。
  3. ``static``：既无时间轴也无动画的静态产物，只渲染一帧（口径 §2.2 的 S/W 退化形态）。

对外只抛两种异常语义：所有**渲染期**异常（JS 报错、空白、超时、缺浏览器）都被收敛进
``{"ok": False, "error": ...}`` 结构化返回值，不向上抛（蒸馏管线用 for-loop 批量跑，不能被
单条样本打断）。
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "DependencyError",
    "RenderEngine",
    "RenderSession",
    "detect_source_kind",
    "source_claims_animation",
    "build_svg_host_html",
    "render_artifact",
    "RENDER_VERSION",
]

RENDER_VERSION = "1.0.0"

# 逐帧截图默认固定静置时间（口径 §2.1：document.fonts.ready + 固定静置 500ms）
DEFAULT_SETTLE_MS = 500
DEFAULT_TIMEOUT_MS = 15000

# Chromium 启动参数：纯软件光栅（--disable-gpu 保证零 GPU 占用）、跨机一致的文本光栅
_CHROMIUM_ARGS = [
    "--disable-gpu",
    "--disable-gpu-compositing",
    "--disable-software-rasterizer",  # 仅影响 GPU 合成路径；软件光栅仍由 Skia 完成
    "--hide-scrollbars",
    "--force-color-profile=srgb",
    "--force-device-scale-factor=1",
    "--font-render-hinting=none",
    "--disable-lcd-text",
    "--disable-dev-shm-usage",       # 容器内 /dev/shm 过小会导致 renderer 崩溃
    "--no-sandbox",                  # 云机容器内以 root 运行时必需
    "--disable-extensions",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
]


class DependencyError(RuntimeError):
    """playwright / chromium 缺失。消息里必须带可执行的修复命令。"""


# --------------------------------------------------------------------------- #
# 产物类型与动画声明的静态判定
# --------------------------------------------------------------------------- #
_SVG_ROOT_RE = re.compile(r"<svg[\s>]", re.IGNORECASE)

# 强信号 = 产物真的声明了"会动的东西"（有驱动源）。命中任一即视为 claims_animation。
# 2026-12-31 修正：改为「只在代码区域做正则匹配」，不再对整份源码做子串匹配——
# 旧实现会把 ``<p>我们提供 window.renderAt(t) 接口</p>`` 这种文案当动画声明，
# 实测蒸馏集 34/309=11% 静态产物被误杀（rootcause 第 3 条）。
_ANIMATION_STRONG_SIGNALS: Tuple[Tuple[str, str], ...] = (
    (
        r"(?:window|globalThis)\s*(?:\.\s*renderAt|\[\s*['\"]renderAt['\"]\s*\])\s*=",
        "window.renderAt 赋值",
    ),
    (r"(?<![\w-])animation\s*:(?!\s*(?:none|inherit|initial|unset)\b)", "css animation shorthand"),
    (r"(?<![\w-])animation-name\s*:", "css animation-name"),
    (r"(?<![\w-])animation-duration\s*:", "css animation-duration"),
    (r"\banimationDuration\s*[:=]", "WAAPI animationDuration"),
    (r"\banimationName\s*[:=]", "WAAPI animationName"),
    (r"\.animate\s*\(", "WAAPI element.animate()"),
    (r"<animateTransform\b", "SMIL animateTransform"),
    (r"<animateMotion\b", "SMIL animateMotion"),
    (r"<animate\b", "SMIL animate"),
    (r"<set\b", "SMIL set"),
    (r"\brequestAnimationFrame\s*\(", "rAF 时钟"),
    (r"\bgsap\b", "GSAP 时间轴"),
    (r"\bTweenMax\b", "GSAP TweenMax"),
    (r"\bTweenLite\b", "GSAP TweenLite"),
)
# 弱信号 = 只写了关键帧定义/通用定时器，不足以单独构成 claims（可能是静态样式或
# 与画面无关的 UI 轮询），但在报告里留痕便于归因。
# setInterval 2026-12-31 从强信号降为弱信号：WebUI 里拿它做计时器/轮询很常见，
# 且渲染引擎根本不把它当时间轴（mode 仍为 static），强判会误杀静态页面。
_ANIMATION_WEAK_SIGNALS: Tuple[Tuple[str, str], ...] = (
    (r"@keyframes\b", "仅 @keyframes 定义"),
    (r"\bsetInterval\s*\(", "setInterval 定时器（非确定性时间轴）"),
)

# 这些标签里的内容属于"代码/样式声明区"，是 claims 判定的合法证据来源
_CODE_REGION_RES: Tuple[re.Pattern, ...] = (
    re.compile(r"<style\b[^>]*>.*?</style\s*>", re.S | re.I),
    re.compile(r"<script\b[^>]*>.*?</script\s*>", re.S | re.I),
)
_ATTR_PROSE_RE = re.compile(
    r"\b(?:aria-label|alt|title|placeholder|content|value|data-label)\s*=\s*(\"[^\"]*\"|'[^']*')",
    re.I,
)


def code_regions_only(text: str) -> str:
    """只保留「代码区域」：标签本身（属性）+ <style>/<script> 内容，剔除全部文案。

    剔除对象：标签之间的文本节点（含 SVG ``<text>`` 文案）、注释、以及
    aria-label/alt/title 等人类可读属性值。
    """
    keep = [m.group(0) for rx in _CODE_REGION_RES for m in rx.finditer(text)]
    masked = text
    for rx in _CODE_REGION_RES:
        masked = rx.sub("\n", masked)
    masked = re.sub(r"<!--.*?-->", " ", masked, flags=re.S)
    markup = re.sub(r">[^<]*<", "><", masked)      # 去掉标签间文案
    markup = _ATTR_PROSE_RE.sub(" ", markup)        # 去掉可读属性文案
    return markup + "\n" + "\n".join(keep)


def detect_source_kind(path: str) -> str:
    """按扩展名 + 内容判定 ``svg`` / ``html``。"""
    ext = Path(path).suffix.lower()
    if ext == ".svg":
        return "svg"
    if ext in (".html", ".htm"):
        return "html"
    # 扩展名不可靠时按内容嗅探（.txt / .svgz / 无后缀产物）
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return "svg" if _SVG_ROOT_RE.search(text) and "<html" not in text.lower() else "html"


def source_claims_animation(text: str) -> Dict[str, Any]:
    """产物源码是否"声称自己是动画"。

    为什么读源码而不只看 ``document.getAnimations()``：Qwen3-VL 那类缺陷
    （``@keyframes`` 里写了非法属性值）会让浏览器把关键帧整体丢弃，
    ``getAnimations()`` 可能为空 —— 只看运行时就会把"坏动画"误判成"静态图"。

    2026-12-31：匹配范围收窄到 :func:`code_regions_only`（代码/样式/属性区），
    文案不再能触发；``renderAt`` 必须匹配赋值形式 ``window.renderAt =``。
    """
    scope = code_regions_only(text)
    signals: List[str] = []
    weak: List[str] = []
    for pattern, label in _ANIMATION_STRONG_SIGNALS:
        if re.search(pattern, scope):
            signals.append(label)
    for pattern, label in _ANIMATION_WEAK_SIGNALS:
        if re.search(pattern, scope):
            weak.append(label)
    return {"claims": bool(signals), "signals": signals, "weak_signals": weak}


# --------------------------------------------------------------------------- #
# SVG → 宿主 HTML
# --------------------------------------------------------------------------- #
_SVG_HEADER_RE = re.compile(r"<\?xml[^>]*\?>|<!DOCTYPE[^>]*>", re.IGNORECASE)


def build_svg_host_html(svg_text: str, width: int, height: int) -> str:
    """把独立 SVG 文件包进宿主 HTML，使其内联样式/脚本按浏览器语义正常执行。

    顺带做两件事：① 去掉 XML 声明与 DOCTYPE（HTML 里内联会变成怪文档模式）；
    ② 给无 width/height 的根 <svg> 补上视口尺寸，避免截出 0×0。
    """
    body = _SVG_HEADER_RE.sub("", svg_text).strip()
    if not re.search(r"<svg[^>]*\bwidth\s*=", body, re.IGNORECASE):
        body = re.sub(
            r"<svg",
            f'<svg width="{width}" height="{height}"',
            body,
            count=1,
            flags=re.IGNORECASE,
        )
    return (
        "<!doctype html>\n<html lang=\"zh\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<style>html,body{margin:0;padding:0;background:#ffffff;}"
        "body{overflow:hidden;}</style>\n</head>\n<body>\n"
        f"{body}\n</body>\n</html>\n"
    )


# --------------------------------------------------------------------------- #
# 注入页面的 JS
# --------------------------------------------------------------------------- #
_JS_PROBE = r"""
() => {
  const num = (v) => (typeof v === 'number' && isFinite(v)) ? v : null;
  const out = {
    has_render_at: typeof window.renderAt === 'function',
    renderAt_arity: (typeof window.renderAt === 'function') ? window.renderAt.length : 0,
    duration: num(window.DURATION),
    duration_ms: num(window.DURATION_MS),
    unit: (typeof window.renderAtUnit === 'string') ? window.renderAtUnit : null,
    animations: (document.getAnimations ? document.getAnimations().length : 0),
    smil_count: document.querySelectorAll('animate, animateTransform, animateMotion, set').length,
    smil_duration: (function () {
      // SMIL 不在 document.getAnimations() 里（Chrome 如此），必须单独探测，
      // 否则会把「SMIL 动画」误判成静态图。
      let mx = 0;
      for (const el of document.querySelectorAll('animate, animateTransform, animateMotion')) {
        const raw = (el.getAttribute('dur') || '').trim();
        const m = /^([0-9.]+)\s*(s|ms)?$/.exec(raw);
        if (m) {
          let v = parseFloat(m[1]);
          if (m[2] === 'ms') v = v / 1000;
          if (isFinite(v)) mx = Math.max(mx, v);
        }
      }
      return mx > 0 ? mx : null;
    })(),
    svg_elements: document.querySelectorAll('svg').length,
    has_gsap: !!(window.gsap),
    viewport: { w: window.innerWidth, h: window.innerHeight },
    doc: {
      w: Math.max(document.documentElement.scrollWidth, document.body ? document.body.scrollWidth : 0),
      h: Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0)
    },
    title: document.title || ''
  };
  return out;
}
"""

_JS_FREEZE_ANIMATIONS = r"""
() => {
  // renderAt 模式下把 CSS/WAAPI 动画钉死在 0ms，防止真实时钟把「纯函数时间轴」污染成非确定性源
  let n = 0;
  try {
    for (const a of document.getAnimations()) {
      try { a.pause(); a.currentTime = 0; n++; } catch (e) {}
    }
  } catch (e) {}
  try {
    if (window.gsap) {
      if (window.gsap.globalTimeline && window.gsap.globalTimeline.pause) window.gsap.globalTimeline.pause();
      if (window.gsap.ticker && window.gsap.ticker.sleep) window.gsap.ticker.sleep();
    }
  } catch (e) {}
  return n;
}
"""

_JS_CALL_RENDER_AT = r"""
async (t) => {
  const r = window.renderAt(t);
  if (r && typeof r.then === 'function') { await r; }
  if (window.gsap) {
    try {
      if (window.gsap.ticker && window.gsap.ticker.tick) window.gsap.ticker.tick();
    } catch (e) {}
  }
  return true;
}
"""

_JS_SEEK_WAAPI = r"""
(args) => {
  const t = args[0];
  const smilDur = (args.length > 1 && args[1]) ? Number(args[1]) : null;
  // 把全部 CSS 动画 / Web Animations 的时间轴钉到归一化进度 t
  let touched = 0;
  const anims = document.getAnimations ? document.getAnimations() : [];
  for (const a of anims) {
    try {
      a.pause();
      const eff = a.effect;
      let delay = 0, dur = 0, iter = 1, endTime = 0;
      if (eff && eff.getTiming) {
        const tm = eff.getTiming();
        delay = Number(tm.delay || 0);
        dur = Number(tm.duration || 0);
        iter = (tm.iterations === Infinity || tm.iterations === undefined) ? 1 : Number(tm.iterations);
      }
      if (eff && eff.getComputedTiming) {
        const ct = eff.getComputedTiming();
        if (!dur || !isFinite(dur)) dur = Number(ct.duration || 0);
        endTime = Number(ct.endTime || 0);
      }
      let total = 0;
      if (dur && isFinite(dur) && dur > 0) total = dur * Math.max(iter || 1, 1);
      else if (endTime && isFinite(endTime) && endTime > 0) total = endTime - delay;
      if (total > 0) { a.currentTime = delay + t * total; touched++; }
    } catch (e) {}
  }
  // SMIL：绝对时间轴 setCurrentTime（与 seek 语义天然一致）
  try {
    const d = smilDur
      || ((typeof window.DURATION === 'number' && isFinite(window.DURATION)) ? window.DURATION : 1);
    for (const svg of document.querySelectorAll('svg')) {
      if (typeof svg.pauseAnimations === 'function') {
        svg.pauseAnimations();
        if (typeof svg.setCurrentTime === 'function') { svg.setCurrentTime(t * d); touched++; }
      }
    }
  } catch (e) {}
  return touched;
}
"""

_JS_PAINT = r"""
() => new Promise(resolve => {
  let done = false;
  const fin = () => { if (!done) { done = true; resolve(true); } };
  requestAnimationFrame(() => requestAnimationFrame(fin));
  setTimeout(fin, 120);
})
"""

_JS_COLLECT_DOM = r"""
(maxElements) => {
  maxElements = maxElements || 4000;
  const canvas = { x0: 0, y0: 0, x1: window.innerWidth, y1: window.innerHeight };
  const SKIP = new Set(['HEAD','META','TITLE','STYLE','SCRIPT','LINK','BASE','NOSCRIPT',
                        'DEFS','LINEARGRADIENT','RADIALGRADIENT','CLIPPATH','MASK','PATTERN',
                        'FILTER','FEMPLOAD','FEDROPSHADOW','FEGAUSSIANBLUR','STOP','TEMPLATE']);
  const SVG_TEXT = new Set(['text','tspan','textPath','tref']);
  let seq = 0;

  const selectorOf = (el) => {
    const parts = [];
    let cur = el, depth = 0;
    while (cur && cur.nodeType === 1 && depth < 5) {
      let part = cur.tagName.toLowerCase();
      if (cur.id) { part += '#' + cur.id; parts.unshift(part); break; }
      const cls = (cur.getAttribute('class') || '').trim().split(/\s+/).filter(Boolean).slice(0, 2);
      if (cls.length) part += '.' + cls.join('.');
      const parent = cur.parentElement;
      if (parent) {
        const sibs = Array.from(parent.children).filter(c => c.tagName === cur.tagName);
        if (sibs.length > 1) part += `:nth-of-type(${sibs.indexOf(cur) + 1})`;
      }
      parts.unshift(part);
      cur = parent; depth++;
    }
    return parts.join(' > ');
  };

  const visible = (el, cs) => {
    if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') return false;
    if (parseFloat(cs.opacity) === 0) return false;
    return true;
  };

  const clipScopeOf = (el) => {
    // 2026-12-31 修正：只认「最近的裁剪祖先」的实际裁剪盒，且 html/body 不计入。
    // 旧实现向上找「任一」祖先带 overflow:hidden 就返回 true —— 防溢出配方里
    // 一句 overflow:hidden 就能把 214px 的横向溢出洗成 informational（rootcause 第 4 条）。
    // 2027-01-01 修正：根 <svg>（el.ownerSVGElement）自身视口不得当作「可安全裁剪」的祖先——
    // 浏览器对根 svg 默认 overflow:hidden，越出 viewBox 的元素会被裁掉，但那正是「越出画布」，
    // 必须走 off_canvas 硬通道（实测 rect y=880 / viewBox 高 300 曾被洗成 clipped 放行）。
    // 嵌套的内层 <svg> 仍保留为合法裁剪祖先。
    const rootSvg = el.ownerSVGElement || null;
    const html = document.documentElement, body = document.body;
    let p = el.parentElement;
    while (p && p !== html && p !== body) {
      if (p === rootSvg) { p = p.parentElement; continue; }
      const cs = getComputedStyle(p);
      const clx = /hidden|clip|scroll|auto/.test(cs.overflowX);
      const cly = /hidden|clip|scroll|auto/.test(cs.overflowY);
      const cp = cs.clipPath && cs.clipPath !== 'none';
      if (clx || cly || cp) {
        const pr = p.getBoundingClientRect();
        return [pr.left, pr.top, pr.right, pr.bottom];
      }
      p = p.parentElement;
    }
    return null;
  };

  const isClippedByScope = (r, scope) => {
    if (!scope) return false;
    return r.left < scope[0] - 0.5 || r.top < scope[1] - 0.5 ||
           r.right > scope[2] + 0.5 || r.bottom > scope[3] + 0.5;
  };

  const hasDirectText = (el) => {
    for (const n of el.childNodes) {
      if (n.nodeType === 3 && n.textContent && n.textContent.trim().length) return true;
    }
    return false;
  };

  const elements = [];
  let scanned = 0;
  for (const el of document.querySelectorAll('*')) {
    if (elements.length >= maxElements) break;
    const tag = el.tagName ? el.tagName.toUpperCase() : '';
    if (SKIP.has(tag)) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none') continue;
    if (!visible(el, cs)) continue;
    const isSvgText = SVG_TEXT.has(el.tagName);
    const txt = (el.textContent || '').trim();
    const isText = isSvgText || (hasDirectText(el) && !el.ownerSVGElement) || (hasDirectText(el) && isSvgText);
    const leaf = (el.children && el.children.length === 0) || isText;
    if (!leaf) continue;
    if (!isText && tag === 'G') continue;
    let r;
    try { r = el.getBoundingClientRect(); } catch (e) { continue; }
    if (!r || r.width <= 0 || r.height <= 0) continue;
    scanned++;
    const scope = clipScopeOf(el);
    elements.push({
      seq: seq++,
      tag: el.tagName ? el.tagName.toLowerCase() : '?',
      selector: selectorOf(el),
      text: isText ? txt.slice(0, 80) : '',
      is_text: !!isText,
      clipped: isClippedByScope(r, scope),
      clip_rect: scope,
      rect: [r.left, r.top, r.right, r.bottom]
    });
  }
  // 隐藏横向溢出通道：容器 overflow-x 裁剪/可滚动但 scrollWidth > clientWidth。
  // html/body 不计入（它们由 page_overflow_x 单独报）。
  const hiddenOverflow = [];
  const htmlEl = document.documentElement, bodyEl = document.body;
  for (const el of document.querySelectorAll('*')) {
    if (hiddenOverflow.length >= 100) break;
    if (!(el instanceof HTMLElement)) continue;
    if (el === htmlEl || el === bodyEl) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none') continue;
    if (!/hidden|clip|scroll|auto/.test(cs.overflowX)) continue;
    const d = (el.scrollWidth || 0) - (el.clientWidth || 0);
    if (d <= 1) continue;
    hiddenOverflow.push({
      tag: el.tagName ? el.tagName.toLowerCase() : '?',
      selector: selectorOf(el),
      text: (el.textContent || '').trim().slice(0, 60),
      overflow_x: Math.round(d * 10) / 10,
      overflow_style: cs.overflowX,
      ellipsis: (cs.textOverflow === 'ellipsis' && cs.whiteSpace === 'nowrap')
    });
  }
  const pageOverflowX = Math.max(
    0,
    Math.max(htmlEl.scrollWidth, bodyEl ? bodyEl.scrollWidth : 0) - htmlEl.clientWidth
  );
  return {
    canvas,
    elements,
    scanned,
    viewport: { w: window.innerWidth, h: window.innerHeight },
    doc: {
      w: Math.max(htmlEl.scrollWidth, bodyEl ? bodyEl.scrollWidth : 0),
      h: Math.max(htmlEl.scrollHeight, bodyEl ? bodyEl.scrollHeight : 0)
    },
    page_overflow_x: pageOverflowX,
    hidden_overflow: hiddenOverflow,
    animations: (document.getAnimations ? document.getAnimations().length : 0)
  };
}
"""


# --------------------------------------------------------------------------- #
# 浏览器引擎
# --------------------------------------------------------------------------- #
class RenderEngine:
    """持有一个 Chromium 实例；每个"会话"= 独立 BrowserContext + 新 Page。

    上下文隔离保证帧确定性测试是"两次互不污染的渲染"（口径 §2.2）。
    """

    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        headless: bool = True,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.timeout_ms = int(timeout_ms)
        self.headless = bool(headless)
        self._pw = None
        self._browser = None
        self._started = False

    # -- lifecycle ---------------------------------------------------------- #
    def start(self) -> "RenderEngine":
        if self._started:
            return self
        try:
            from playwright.sync_api import sync_playwright  # noqa: WPS433（延迟导入便于给出清晰报错）
        except ImportError as exc:
            raise DependencyError(
                "未检测到 playwright 依赖。请执行：\n"
                "    pip install -r scripts/verify/requirements.txt\n"
                f"（原始错误：{exc}）"
            ) from exc
        try:
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(
                headless=self.headless, args=list(_CHROMIUM_ARGS)
            )
        except Exception as exc:  # noqa: BLE001
            self.close()
            msg = str(exc)
            if "Executable doesn't exist" in msg or "playwright install" in msg or "browsertype.launch" in msg.lower():
                raise DependencyError(
                    "Chromium 浏览器二进制缺失。请执行（一次性，约 150MB）：\n"
                    "    python -m playwright install chromium\n"
                    f"（原始错误：{msg.splitlines()[0] if msg else exc!r}）"
                ) from exc
            raise DependencyError(f"Chromium 启动失败：{msg[:400]}") from exc
        self._started = True
        return self

    def close(self) -> None:
        for obj, meth in ((self._browser, "close"), (self._pw, "stop")):
            if obj is not None:
                try:
                    getattr(obj, meth)()
                except Exception:  # noqa: BLE001
                    pass
        self._browser = None
        self._pw = None
        self._started = False

    def __enter__(self) -> "RenderEngine":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def new_session(self, url: str) -> "RenderSession":
        if not self._started:
            self.start()
        ctx = self._browser.new_context(
            viewport={"width": self.width, "height": self.height},
            device_scale_factor=1,
            is_mobile=False,
            has_touch=False,
            locale="zh-CN",
            timezone_id="UTC",
            reduced_motion="no-preference",
            color_scheme="light",
        )
        return RenderSession(ctx, url, self.timeout_ms)


class RenderSession:
    """一次独立渲染会话（一个 BrowserContext + 一个 Page），自带错误采集。"""

    def __init__(self, context: Any, url: str, timeout_ms: int) -> None:
        self._ctx = context
        self._url = url
        self._timeout_ms = timeout_ms
        self.page = None
        self.page_errors: List[str] = []
        self.console_errors: List[str] = []
        self.request_failures: List[str] = []
        self.timeouts: List[str] = []
        self.fatal: Optional[str] = None
        self.probe_result: Dict[str, Any] = {}

    # -- 打开页面 ----------------------------------------------------------- #
    def open(self) -> "RenderSession":
        try:
            page = self._ctx.new_page()
        except Exception as exc:  # noqa: BLE001
            self.fatal = f"new_page_failed: {exc}"
            return self
        self.page = page
        page.set_default_timeout(self._timeout_ms)
        page.on("pageerror", lambda err: self.page_errors.append(str(err)))
        page.on(
            "console",
            lambda m: self.console_errors.append(m.text) if m.type == "error" else None,
        )
        page.on(
            "requestfailed",
            lambda r: self.request_failures.append(
                f"{r.url} :: {(r.failure or 'unknown')}"
            ),
        )
        try:
            page.goto(self._url, wait_until="load", timeout=self._timeout_ms)
        except Exception as exc:  # noqa: BLE001
            self.fatal = f"goto_failed: {type(exc).__name__}: {str(exc)[:200]}"
            return self
        try:
            page.evaluate("() => document.fonts.ready.then(() => true)")
        except Exception:  # noqa: BLE001
            pass
        return self

    # -- 时间轴 ------------------------------------------------------------- #
    def probe(self) -> Dict[str, Any]:
        if self.page is None:
            return {}
        try:
            self.probe_result = self.page.evaluate(_JS_PROBE) or {}
        except Exception as exc:  # noqa: BLE001
            self.fatal = self.fatal or f"probe_failed: {exc}"
            self.probe_result = {}
        return self.probe_result

    def freeze_animations(self) -> int:
        if self.page is None:
            return 0
        try:
            return int(self.page.evaluate(_JS_FREEZE_ANIMATIONS) or 0)
        except Exception:  # noqa: BLE001
            return 0

    def apply(self, mode: str, value: float, smil_duration: Optional[float] = None) -> None:
        """把画面钉到归一化进度 value（对 renderAt 传入按其单位换算后的值）。"""
        if self.page is None:
            return
        if mode == "renderAt":
            self.page.evaluate(_JS_CALL_RENDER_AT, value)
        elif mode in ("waapi", "smil"):
            self.page.evaluate(_JS_SEEK_WAAPI, [value, smil_duration])
        # static: 不动

    def settle(self, ms: int = 0) -> None:
        if self.page is None:
            return
        try:
            self.page.evaluate(_JS_PAINT)
        except Exception:  # noqa: BLE001
            pass
        if ms > 0:
            try:
                self.page.wait_for_timeout(ms)
            except Exception:  # noqa: BLE001
                pass

    # -- 截图 --------------------------------------------------------------- #
    def screenshot(self, path: str) -> bool:
        if self.page is None:
            self.timeouts.append(f"screenshot_without_page: {os.path.basename(path)}")
            return False
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        try:
            self.page.screenshot(
                path=path, type="png", full_page=False, animations="allow", caret="hide"
            )
            return True
        except Exception as exc:  # noqa: BLE001
            self.timeouts.append(f"{os.path.basename(path)}: {type(exc).__name__}: {str(exc)[:160]}")
            return False

    def collect_dom(self, max_elements: int = 4000) -> Dict[str, Any]:
        if self.page is None:
            return {}
        try:
            return self.page.evaluate(_JS_COLLECT_DOM, max_elements) or {}
        except Exception as exc:  # noqa: BLE001
            self.fatal = self.fatal or f"dom_collect_failed: {exc}"
            return {}

    def error_bundle(self) -> Dict[str, Any]:
        return {
            "page_errors": list(self.page_errors),
            "console_errors": list(self.console_errors),
            "request_failures": list(self.request_failures),
            "timeouts": list(self.timeouts),
            "fatal": self.fatal,
            "aborted": self.fatal is not None,
        }

    def close(self) -> None:
        try:
            if self.page is not None:
                self.page.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._ctx.close()
        except Exception:  # noqa: BLE001
            pass
        self.page = None


# --------------------------------------------------------------------------- #
# 时间轴规划
# --------------------------------------------------------------------------- #
@dataclass
class Timeline:
    mode: str = "static"                     # renderAt | waapi | smil | static
    unit: str = "normalized"                 # normalized | seconds | milliseconds
    duration_seconds: Optional[float] = None
    has_render_at: bool = False
    animations: int = 0
    smil_count: int = 0
    smil_duration: Optional[float] = None

    def to_value(self, point: float) -> float:
        """归一化进度 → 传给 renderAt 的实参。"""
        if self.mode != "renderAt" or self.unit == "normalized" or not self.duration_seconds:
            return point
        if self.unit == "milliseconds":
            return point * self.duration_seconds * 1000.0
        return point * self.duration_seconds

    def as_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "unit": self.unit,
            "duration_seconds": self.duration_seconds,
            "has_render_at": self.has_render_at,
            "animations": self.animations,
            "smil_count": self.smil_count,
            "smil_duration": self.smil_duration,
        }


def plan_timeline(probe: Dict[str, Any], requested: str = "auto") -> Timeline:
    """按探测结果选时间轴模式。``requested`` ∈ auto|renderAt|waapi|smil|static。"""
    has_ra = bool(probe.get("has_render_at"))
    anims = int(probe.get("animations") or 0)
    smil = int(probe.get("smil_count") or 0)
    smil_dur = probe.get("smil_duration")
    if requested == "static":
        return Timeline(mode="static", has_render_at=has_ra, animations=anims, smil_count=smil)
    if requested == "renderAt":
        return _timeline_for_render_at(probe)
    if requested == "waapi":
        mode = "waapi" if anims else ("smil" if smil else "static")
        return Timeline(
            mode=mode,
            has_render_at=has_ra,
            animations=anims,
            smil_count=smil,
            smil_duration=smil_dur,
            duration_seconds=smil_dur if mode == "smil" else None,
        )
    if requested == "smil":
        return Timeline(
            mode="smil" if smil else "static",
            has_render_at=has_ra,
            animations=anims,
            smil_count=smil,
            smil_duration=smil_dur,
            duration_seconds=smil_dur,
        )
    if has_ra:
        return _timeline_for_render_at(probe)
    if anims > 0:
        return Timeline(
            mode="waapi",
            has_render_at=has_ra,
            animations=anims,
            smil_count=smil,
            smil_duration=smil_dur,
        )
    if smil > 0:
        return Timeline(
            mode="smil",
            has_render_at=has_ra,
            animations=anims,
            smil_count=smil,
            smil_duration=smil_dur,
            duration_seconds=smil_dur,
        )
    return Timeline(mode="static", has_render_at=has_ra, animations=anims, smil_count=smil)


def _timeline_for_render_at(probe: Dict[str, Any]) -> Timeline:
    unit = probe.get("unit")
    dur = probe.get("duration")
    dur_ms = probe.get("duration_ms")
    if unit in ("normalized", "seconds", "milliseconds"):
        pass
    elif dur_ms is not None:
        unit = "milliseconds"
    elif dur is not None:
        unit = "seconds"
    else:
        unit = "normalized"
    duration = None
    if dur_ms is not None:
        duration = float(dur_ms) / 1000.0
    elif dur is not None:
        duration = float(dur)
    return Timeline(
        mode="renderAt",
        unit=unit or "normalized",
        duration_seconds=duration,
        has_render_at=True,
        animations=int(probe.get("animations") or 0),
    )


def sample_points(frames: int, mode: str) -> List[float]:
    """采样点：N 帧均匀覆盖 [0,1]；静态产物只取 1 帧。"""
    if mode == "static":
        return [0.0]
    n = max(2, int(frames))
    return [round(i / (n - 1), 6) for i in range(n)]


def seek_points() -> List[Tuple[float, float]]:
    """口径 §2.3：b ∈ {10,30,50,70,90}%，a = b − 20%（且 a ≥ 0）。"""
    out: List[Tuple[float, float]] = []
    for b in (0.1, 0.3, 0.5, 0.7, 0.9):
        out.append((round(max(0.0, b - 0.2), 6), round(b, 6)))
    return out


# --------------------------------------------------------------------------- #
# 渲染主流程
# --------------------------------------------------------------------------- #
def _frame_name(prefix: str, index: int) -> str:
    return f"{prefix}_{index:03d}.png"


def _prepare_url(input_path: str, kind: str, width: int, height: int, work_dir: str) -> Tuple[str, Optional[str]]:
    """返回 (page_url, 临时宿主文件路径或 None)。"""
    src = Path(input_path).resolve()
    if kind == "svg":
        svg_text = src.read_text(encoding="utf-8", errors="replace")
        html = build_svg_host_html(svg_text, width, height)
        host = Path(work_dir).resolve() / f"_host_{src.stem}_{uuid.uuid4().hex[:8]}.html"
        host.write_text(html, encoding="utf-8")
        return host.as_uri(), str(host)
    return src.as_uri(), None


def _render_pass(
    engine: RenderEngine,
    url: str,
    out_dir: str,
    prefix: str,
    points: Sequence[float],
    timeline_mode: str,
    unit_map: Timeline,
    settle_ms: int,
) -> Dict[str, Any]:
    """单个独立会话渲染一帧序列。"""
    frames: List[str] = []
    # 口径 §2.1：无确定性时间轴的静态产物走"固定静置"，默认 500ms 后再截图；
    # 动画类由时间轴驱动，不需要靠等待来收敛，settle=0 才不会引入时钟抖动。
    effective_settle = settle_ms if settle_ms > 0 else (
        DEFAULT_SETTLE_MS if timeline_mode == "static" else 0
    )
    sess = engine.new_session(url).open()
    try:
        probe = sess.probe()
        if timeline_mode == "renderAt":
            sess.freeze_animations()
        for i, p in enumerate(points):
            if sess.fatal:
                break
            try:
                sess.apply(timeline_mode, unit_map.to_value(p), unit_map.smil_duration)
            except Exception as exc:  # noqa: BLE001
                sess.fatal = f"apply_failed(t={p}): {type(exc).__name__}: {str(exc)[:160]}"
                break
            sess.settle(effective_settle)
            path = os.path.join(out_dir, _frame_name(prefix, i))
            if not sess.screenshot(path):
                break
            frames.append(path)
        return {
            "frames": frames,
            "probe": probe,
            "errors": sess.error_bundle(),
        }
    finally:
        sess.close()


def _render_seek_pair(
    engine: RenderEngine,
    url: str,
    out_dir: str,
    index: int,
    a: float,
    b: float,
    timeline_mode: str,
    timeline: Timeline,
) -> Dict[str, Any]:
    """会话甲：直接到 b；会话乙：先 a 再 seek 到 b。"""
    seq_path = os.path.join(out_dir, _frame_name("seek_seq", index))
    seek_path = os.path.join(out_dir, _frame_name("seek_alt", index))

    s1 = engine.new_session(url).open()
    try:
        if timeline_mode == "renderAt":
            s1.freeze_animations()
        s1.apply(timeline_mode, timeline.to_value(b), timeline.smil_duration)
        s1.settle(0)
        ok1 = s1.screenshot(seq_path) if not s1.fatal else False
        err1 = s1.error_bundle()
    finally:
        s1.close()

    s2 = engine.new_session(url).open()
    try:
        if timeline_mode == "renderAt":
            s2.freeze_animations()
        s2.apply(timeline_mode, timeline.to_value(a), timeline.smil_duration)
        s2.settle(0)
        s2.apply(timeline_mode, timeline.to_value(b), timeline.smil_duration)
        s2.settle(0)
        ok2 = s2.screenshot(seek_path) if not s2.fatal else False
        err2 = s2.error_bundle()
    finally:
        s2.close()

    return {
        "index": index,
        "a": a,
        "b": b,
        "seq_frame": seq_path if ok1 else None,
        "seek_frame": seek_path if ok2 else None,
        "errors": {"seq": err1, "seek": err2},
    }


def render_artifact(
    input_path: str,
    out_dir: str,
    frames: int = 12,
    width: int = 800,
    height: int = 600,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    timeline: str = "auto",
    settle_ms: int = 0,
    do_seek: bool = True,
    collect_dom: bool = True,
    keep_host: bool = False,
) -> Dict[str, Any]:
    """渲染一个 SVG/HTML 产物并返回结构化结果（**永不向上抛异常**）。

    返回键：ok / error / error_type / kind / canvas / timeline / claims_animation /
           frames_a / frames_b / seek / dom / errors / timings / out_dir。
    """
    t0 = time.time()
    # 入口处统一转绝对路径：后续要 .as_uri() 造 file:// URL，相对路径会抛
    # ValueError: relative path can't be expressed as a file URI。
    input_path = os.path.abspath(input_path)
    out_dir = os.path.abspath(out_dir)
    result: Dict[str, Any] = {
        "ok": False,
        "error": None,
        "error_type": None,
        "render_version": RENDER_VERSION,
        "input": os.path.abspath(input_path),
        "out_dir": os.path.abspath(out_dir),
        "kind": None,
        "canvas": {"x0": 0, "y0": 0, "x1": int(width), "y1": int(height)},
        "timeline": {},
        "claims_animation": {},
        "frames_a": [],
        "frames_b": [],
        "dom": {},
        "dom_errors": {},
        "errors": {},
        "seek": {"applicable": False, "pairs": []},
        "timings": {},
    }

    if not os.path.isfile(input_path):
        result["error"] = f"输入文件不存在: {input_path}"
        result["error_type"] = "input_not_found"
        return result

    try:
        os.makedirs(out_dir, exist_ok=True)
        source_text = Path(input_path).read_text(encoding="utf-8", errors="replace")
        kind = detect_source_kind(input_path)
        result["kind"] = kind
        result["claims_animation"] = source_claims_animation(source_text)

        host_file: Optional[str] = None
        url, host_file = _prepare_url(input_path, kind, width, height, out_dir)
        result["page_url"] = url

        engine = RenderEngine(width=width, height=height, timeout_ms=timeout_ms)
        try:
            engine.start()
        except DependencyError as exc:
            result["error"] = str(exc)
            result["error_type"] = "dependency_missing"
            result["errors"] = {
                "page_errors": [],
                "console_errors": [],
                "request_failures": [],
                "timeouts": [],
                "fatal": str(exc),
                "aborted": True,
            }
            return result

        try:
            # ---- 探测时间轴（用独立会话，不污染 pass 帧）------------------- #
            probe_sess = engine.new_session(url).open()
            try:
                probe = probe_sess.probe()
                probe_errors = probe_sess.error_bundle()
            finally:
                probe_sess.close()
            tl = plan_timeline(probe, timeline)
            result["timeline"] = dict(
                tl.as_dict(), probe=probe, requested=timeline
            )
            result["canvas"] = {
                "x0": 0,
                "y0": 0,
                "x1": int(width),
                "y1": int(height),
            }

            pts = sample_points(frames, tl.mode)

            # ---- pass A ---------------------------------------------------- #
            ta = time.time()
            pass_a = _render_pass(engine, url, out_dir, "frameA", pts, tl.mode, tl, settle_ms)
            result["timings"]["pass_a_ms"] = int((time.time() - ta) * 1000)
            result["frames_a"] = pass_a["frames"]

            # ---- pass B（全新上下文，测帧确定性）--------------------------- #
            tb = time.time()
            pass_b = _render_pass(engine, url, out_dir, "frameB", pts, tl.mode, tl, settle_ms)
            result["timings"]["pass_b_ms"] = int((time.time() - tb) * 1000)
            result["frames_b"] = pass_b["frames"]

            # ---- DOM 通道（越界/重叠），用独立会话取一帧稳定态 ------------- #
            if collect_dom:
                tc = time.time()
                dom_sess = engine.new_session(url).open()
                try:
                    if tl.mode == "renderAt":
                        dom_sess.freeze_animations()
                        dom_sess.apply("renderAt", tl.to_value(0.5))
                        dom_sess.settle(0)
                    dom = dom_sess.collect_dom()
                    result["dom"] = dom
                    result["dom_errors"] = dom_sess.error_bundle()
                finally:
                    dom_sess.close()
                result["timings"]["dom_ms"] = int((time.time() - tc) * 1000)

            # ---- seek 一致性 ---------------------------------------------- #
            if do_seek and tl.mode in ("renderAt", "waapi", "smil"):
                td = time.time()
                pairs = []
                for i, (a, b) in enumerate(seek_points()):
                    rec = _render_seek_pair(
                        engine, url, out_dir, i, a, b, tl.mode, tl
                    )
                    pairs.append(rec)
                result["seek"] = {"applicable": True, "mode": tl.mode, "pairs": pairs}
                result["timings"]["seek_ms"] = int((time.time() - td) * 1000)
            else:
                result["seek"] = {
                    "applicable": False,
                    "reason": "static_or_disabled",
                    "mode": tl.mode,
                    "pairs": [],
                }

            # ---- 错误聚合（取三次会话的并集，任一触发即记）---------------- #
            merged = {
                "page_errors": [],
                "console_errors": [],
                "request_failures": [],
                "timeouts": [],
                "fatal": None,
                "aborted": False,
            }
            for bundle in (probe_errors, pass_a["errors"], pass_b["errors"]):
                for key in ("page_errors", "console_errors", "request_failures", "timeouts"):
                    for item in bundle.get(key) or []:
                        if item not in merged[key]:
                            merged[key].append(item)
                if bundle.get("fatal") and not merged["fatal"]:
                    merged["fatal"] = bundle["fatal"]
                merged["aborted"] = merged["aborted"] or bool(bundle.get("aborted"))
            result["errors"] = merged
            result["ok"] = not merged["fatal"] and bool(result["frames_a"]) and bool(result["frames_b"])
            if not result["ok"] and not result["error"]:
                result["error"] = (
                    merged["fatal"]
                    or "; ".join(merged["page_errors"][:3])
                    or "; ".join(merged["console_errors"][:3])
                    or "; ".join(merged["timeouts"][:3])
                    or "no_frames_produced"
                )
                result["error_type"] = "render_failed"
        finally:
            engine.close()
            if host_file and not keep_host:
                try:
                    os.remove(host_file)
                except OSError:
                    pass
    except DependencyError as exc:
        result["error"] = str(exc)
        result["error_type"] = "dependency_missing"
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["error_type"] = "unexpected"
        # 关键：异常必须落进 errors.fatal，否则下游只看到"没有帧"这条症状，
        # 看不到真正的原因（曾经把一个 ValueError 埋成 no_frames_produced）。
        result["errors"] = {
            "page_errors": [],
            "console_errors": [],
            "request_failures": [],
            "timeouts": [],
            "fatal": f"{type(exc).__name__}: {exc}",
            "aborted": True,
        }
    result["timings"]["total_ms"] = int((time.time() - t0) * 1000)
    return result


def check_environment() -> Dict[str, Any]:
    """依赖自检（不启动浏览器渲染，仅探测可导入性与二进制是否存在）。"""
    info: Dict[str, Any] = {"ok": False, "playwright": None, "chromium": None, "pillow": None, "numpy": None}
    try:
        import playwright  # noqa: F401

        info["playwright"] = getattr(playwright, "__version__", "installed")
    except ImportError:
        info["playwright"] = None
    try:
        from PIL import __version__ as pil_ver  # type: ignore

        info["pillow"] = pil_ver
    except ImportError:
        info["pillow"] = None
    try:
        from numpy import __version__ as np_ver  # type: ignore

        info["numpy"] = np_ver
    except ImportError:
        info["numpy"] = None
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            exe = pw.chromium.executable_path
            info["chromium"] = exe if os.path.exists(exe) else None
            info["chromium_path_note"] = exe
    except Exception as exc:  # noqa: BLE001
        info["chromium"] = None
        info["chromium_error"] = str(exc)[:200]
    info["ok"] = bool(info["playwright"] and info["chromium"] and info["pillow"] and info["numpy"])
    return info


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(check_environment(), ensure_ascii=False, indent=2))

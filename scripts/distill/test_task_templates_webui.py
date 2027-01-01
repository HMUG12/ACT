#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""a_webui_page 模板回归断言（CP5 行动项 #7）。

运行：python scripts/distill/test_task_templates_webui.py
只读检查，不生成评测数据。任何断言失败会抛 AssertionError 并以非 0 退出。
"""
from __future__ import annotations

import inspect
import py_compile
import sys
from pathlib import Path

DISTILL_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = DISTILL_DIR / "task_templates.py"

sys.path.insert(0, str(DISTILL_DIR))
import task_templates as tt  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"PASS  {message}")


def main() -> None:
    # 1) 语法编译：f-string / 双花括号转义无误
    py_compile.compile(str(MODULE_PATH), doraise=True)
    check(True, "py_compile 通过（f-string 无语法错误）")
    compile(MODULE_PATH.read_text(encoding="utf-8"), str(MODULE_PATH), "exec")
    check(True, "compile(..., 'exec') 通过")

    # 2) 签名必须保持 (description, style="现代简约", extra="")
    fn = tt.a_webui_page
    check(callable(fn), "a_webui_page 可调用")
    params = list(inspect.signature(fn).parameters.values())
    check(
        [p.name for p in params] == ["description", "style", "extra"],
        "a_webui_page 参数名仍为 description, style, extra",
    )
    check(params[0].default is inspect.Parameter.empty, "description 仍为必填")
    check(params[1].default == "现代简约", "style 默认值仍为 '现代简约'")
    check(params[2].default == "", "extra 默认值仍为 ''")
    check(
        len(inspect.signature(fn).parameters) == 3,
        "a_webui_page 仍只有 3 个参数（没有新增必填参数）",
    )

    # 3) 可调用并产出字符串
    prompt = fn("测试需求：生成一个 Memore-D1 宣传页")
    check(isinstance(prompt, str) and len(prompt) > 500, "a_webui_page 返回非空 prompt 字符串")
    prompt_extra = fn("测试需求", "技术发布页", "请特别注意移动端")
    check("技术发布页" in prompt_extra and "请特别注意移动端" in prompt_extra, "style / extra 参数仍正常插入")
    check("{{" not in prompt and "}}" not in prompt, "双花括号转义正确（输出不含 {{ / }}）")
    check("{description}" not in prompt and "{style}" not in prompt, "没有未展开的 f-string 占位符")

    # 4) 关键约束词：6 条规格缺口 + 3 条设计细节 + 自检
    required = [
        ("nav 高度 64", "导航高度约束"),
        ("#111827", "导航链接用正文色"),
        ("stroke-width: 1.5", "图标显式 stroke-width"),
        ("fill=\"none\"", "图标显式 fill"),
        ("repeat(5", "5 卡同排一行"),
        ("h2", "每个 section 有 h2"),
        ("32px", "区块间距 ≥32px"),
        ("ghost", "次按钮 ghost"),
        ("overflow-x", "防溢出 / 代码块策略"),
        ("200px", "Hero 示意图宽度上限"),
        ("display:inline-block", "tag/badge inline-block"),
        ("margin-left:0", "dd 默认缩进清零"),
        ("交付前自检", "交付前自检段"),
    ]
    for token, label in required:
        check(token in prompt, f"包含关键约束词：{token}（{label}）")

    # 允许 stroke-width:1.5 无空格写法也满足模板要求
    check(
        "stroke-width: 1.5" in prompt or "stroke-width:1.5" in prompt,
        "包含 stroke-width: 1.5 / stroke-width:1.5 之一",
    )

    # 5) 其它 14 个模板仍全部可调用
    other_calls = {
        "A_svg_illustration": {"topic": "测试主题"},
        "A_svg_animation": {"description": "测试动画"},
        "B_spatial": {"frames_desc": "3"},
        "B_dynamics": {"n_frames": 3},
        "B_aesthetic": {},
        "B_self_eval": {"code": "<svg></svg>"},
        "C_fix": {"old_code": "<svg></svg>", "critique": "元素越界"},
        "D_plan": {"requirement": "做一个开场动画"},
        "E_spec": {"vague_request": "画一只猫"},
        "F_code_impl": {"spec": "返回两数之和"},
        "F_code_debug": {"code": "function f(){}", "symptom": "没有返回值"},
        "F_code_explain": {"code": "function f(){return 1;}"},
        "G_brief_done": {"done_summary": "已完成"},
        "G_brief_followup": {"detail": "改了导航样式"},
    }
    remaining = sorted(set(tt.TEMPLATES) - {"A_webui_page"})
    check(len(remaining) == 14, f"除 a_webui_page 外仍有 14 个模板（实际 {len(remaining)}）")
    check(
        set(other_calls) == set(remaining),
        "其余 14 个模板均已覆盖调用参数",
    )
    for name in remaining:
        func = tt.TEMPLATES[name]
        out = func(**other_calls[name])
        check(isinstance(out, str) and len(out) > 0, f"模板仍可调用：{name}")

    # 6) 注册表未被破坏
    check(tt.TEMPLATES["A_webui_page"] is fn, "TEMPLATES['A_webui_page'] 仍指向 a_webui_page")
    for cls, names in tt.TASK_CLASSES.items():
        for name in names:
            check(name in tt.TEMPLATES, f"TASK_CLASSES[{cls}] 引用的 {name} 仍在 TEMPLATES 中")

    print("\n全部断言通过：a_webui_page 规格补齐，其它模板未受影响。")


if __name__ == "__main__":
    main()

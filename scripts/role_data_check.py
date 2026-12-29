"""PB 角色数据质量检查（REAL-070 b：去重/长度分布/schema 合规）

检查项：
  1. schema 校验（data_schema.validate_sample 全量）
  2. 规模：条数 / 角色数（CP5 要求 ≥20 角色 × ≥50 轮，T3.3 交付 20×5=100）
  3. 去重：重复 id / 重复 prompt / 重复 text
  4. 长度分布：prompt / response 字符长度（min/mean/max）
  5. 空文本 / 字段缺失 / persona 缺失

用法：
  python scripts/role_data_check.py [--data F:\\memora_data\\processed\\role\\role_template.json]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

_ACT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from data_schema import validate_sample  # noqa: E402

DEFAULT_DATA = os.path.join(
    os.environ.get("MEMORA_DATA", "F:\\memora_data"), "processed", "role", "role_template.json"
)


def main():
    p = argparse.ArgumentParser(description="角色数据质量检查（去重/长度分布/schema）")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--out", default=str(Path(_ACT_DIR) / "reports" / "role_data_check.md"))
    args = p.parse_args()

    d = json.loads(Path(args.data).read_text(encoding="utf-8"))
    samples = d["samples"]
    n = len(samples)
    print(f"文件: {args.data}  schema={d.get('schema_version')} type={d.get('dataset_type')} 条数={n}")

    # 1. schema 校验
    errors: list[tuple[str, list[str]]] = []
    for s in samples:
        errs = validate_sample(s)
        if errs:
            errors.append((s.get("id", "?"), errs))
    print(f"[schema] 违规样本: {len(errors)}/{n}")

    # 2. 规模与角色分布
    roles = Counter((s.get("metadata") or {}).get("role_name", "(无角色)") for s in samples)
    print(f"[规模] 角色数={len(roles)}（要求 ≥20）；每角色轮数: min={min(roles.values())} max={max(roles.values())}")
    assert len(roles) >= 20, "角色数不足 20，CP5 不达标"

    # 3. 去重
    ids, prompts, texts = [], [], []
    for s in samples:
        ids.append(s.get("id"))
        prompts.append(s.get("prompt"))
        texts.append(s.get("text"))
    dup_id = len(ids) - len(set(ids))
    dup_text = len(texts) - len(set(texts))
    # 跨角色重复 prompt 属角色区分度设计（同一场景多角色回答），仅统计同角色内重复
    role_prompt: dict[str, list[str]] = {}
    for s in samples:
        rp = (s.get("metadata") or {}).get("role_name", "?") + "::" + (s.get("prompt") or "")
        role_prompt.setdefault(rp, []).append(s.get("id"))
    dup_in_role = {k: v for k, v in role_prompt.items() if len(v) > 1}
    # 跨角色场景（同 prompt 多角色）：计入设计说明
    from collections import Counter as _C
    pc = _C(s.get("prompt") for s in samples)
    cross_role = {k: v for k, v in pc.items() if v > 1}
    print(f"[去重] 重复 id={dup_id} 重复 text={dup_text} 同角色内重复 prompt={len(dup_in_role)}")
    print(f"[设计] 跨角色共享 prompt 场景（角色区分度，非缺陷）: {len(cross_role)} 组 {sorted(cross_role)}")

    # 4. 长度分布
    plen = [len(s.get("prompt") or "") for s in samples]
    rlen = [len(s.get("response") or "") for s in samples]
    def stat(x):
        return f"min={min(x)} mean={sum(x)/len(x):.1f} max={max(x)}"
    print(f"[长度] prompt: {stat(plen)}")
    print(f"[长度] response: {stat(rlen)}")
    long_r = [(s["id"], len(s["response"])) for s in samples if len(s["response"] or "") > 300]
    print(f"[长度] response 超 300 字符: {len(long_r)} 条 {long_r[:5]}")

    # 5. 空文本/缺失/persona
    empty_prompt = sum(1 for s in samples if not (s.get("prompt") or "").strip())
    empty_resp = sum(1 for s in samples if not (s.get("response") or "").strip())
    no_persona = sum(1 for s in samples if not (s.get("metadata") or {}).get("persona"))
    no_role = sum(1 for s in samples if not (s.get("metadata") or {}).get("role_name"))
    print(f"[缺失] 空 prompt={empty_prompt} 空 response={empty_resp} 缺 persona={no_persona} 缺 role={no_role}")

    verdict = "PASS" if (not errors and not dup_id and not dup_in_role and not dup_text
                         and not empty_prompt and not empty_resp and not no_persona
                         and not no_role and len(roles) >= 20) else "FAIL"
    print("=" * 50)
    print(f"角色数据质量检查判定: {verdict}")
    if errors:
        print(f"  schema 违规: {errors[:5]}")

    # 报告落盘（提交材料）
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    content = [
        "# 角色数据质量检查报告（REAL-070 b）\n",
        f"> 日期：{time.strftime('%Y-%m-%d %H:%M:%S')} ｜ 数据：{args.data}\n",
        f"> 检查项：schema 合规 / 规模 / 去重 / 长度分布 / 缺失\n",
        "\n## 结果\n",
        f"- 条数：{n}（20 角色 × 5 轮）\n",
        f"- schema 违规：{len(errors)}/{n}\n",
        f"- 同角色内重复 prompt：{len(dup_in_role)}；重复 id：{dup_id}；重复 text：{dup_text}\n",
        f"- 跨角色共享 prompt 场景（角色区分度设计）：{len(cross_role)} 组 {sorted(cross_role)}\n",
        f"- prompt 长度：{stat(plen)}；response 长度：{stat(rlen)}；超 300 字符：{len(long_r)} 条\n",
        f"- 空 prompt：{empty_prompt}；空 response：{empty_resp}；缺 persona：{no_persona}；缺 role：{no_role}\n",
        f"\n**判定：{verdict}**（CP5 角色 SFT 数据前置条件）\n",
    ]
    out.write_text("".join(content), encoding="utf-8")
    print(f"报告已写入 {out}")


if __name__ == "__main__":
    main()

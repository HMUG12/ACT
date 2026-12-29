"""Memora 统一数据格式规范（CP3 公共库）

三类数据集统一 JSON schema（格式统一 + 严格隔离）：
  - pretrain（预训练语料，TinyStories）
  - empathy（共情 SFT 数据，EmpatheticDialogues + 中文高情商）
  - role（角色扮演数据模板）

每条样本结构：
{
  "id": "唯一编号",
  "type": "pretrain | empathy | role",
  "text": "可直接用于语言建模的完整文本（SFT 类为 User/Assistant 拼接）",
  "prompt": "仅 empathy/role：用户输入（SFT 输入部分）",
  "response": "仅 empathy/role：目标回复（SFT loss 部分）",
  "metadata": {"source", "lang", "split", "emotion?", "role_name?"}
}

隔离原则：三类数据分别落盘于独立子目录，互不混排；
训练/验证划分在 metadata.split 标记，保证测试集不泄漏进训练。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Schema 常量
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "1.0"
DATASET_TYPES = ("pretrain", "empathy", "role")
LANGS = ("en", "zh")
SPLITS = ("train", "val", "test")

# 对话拼接模板（SFT 类样本的 text 字段）
USER_PREFIX = "User: "
ASSISTANT_PREFIX = "Assistant: "


def make_dialog_text(prompt: str, response: str) -> str:
    """将 prompt/response 拼接为完整对话文本。"""
    return f"{USER_PREFIX}{prompt}\n{ASSISTANT_PREFIX}{response}"


def make_sample(
    sample_id: str,
    dtype: str,
    text: str | None = None,
    prompt: str | None = None,
    response: str | None = None,
    metadata: dict | None = None,
) -> dict:
    """构造一条标准样本（自动补全 text 并校验字段）。"""
    assert dtype in DATASET_TYPES, f"未知数据类型: {dtype}"
    meta = dict(metadata or {})
    if dtype == "pretrain":
        assert text is not None, "pretrain 样本必须提供 text"
    else:
        assert prompt is not None and response is not None, "empathy/role 样本必须提供 prompt+response"
        if text is None:
            text = make_dialog_text(prompt, response)
    meta.setdefault("source", "unknown")
    meta.setdefault("lang", "en" if re.search(r"[\u4e00-\u9fff]", text or "") else "en")
    meta.setdefault("split", "train")
    return {
        "id": sample_id,
        "type": dtype,
        "text": text,
        "prompt": prompt,
        "response": response,
        "metadata": meta,
    }


def validate_sample(s: dict) -> list[str]:
    """校验单条样本，返回错误列表（空 = 合法）。"""
    errs = []
    if s.get("type") not in DATASET_TYPES:
        errs.append(f"type 非法: {s.get('type')}")
    if not s.get("id"):
        errs.append("缺少 id")
    if not s.get("text"):
        errs.append("缺少 text")
    if s.get("type") in ("empathy", "role"):
        if not s.get("prompt") or not s.get("response"):
            errs.append("empathy/role 样本缺少 prompt/response")
    meta = s.get("metadata") or {}
    if meta.get("split") and meta["split"] not in SPLITS:
        errs.append(f"split 非法: {meta['split']}")
    return errs


def save_dataset(samples: list[dict], path: str | os.PathLike) -> dict:
    """保存数据集到 JSON 文件，返回统计信息。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for s in samples:
        errs = validate_sample(s)
        if errs:
            raise ValueError(f"样本 {s.get('id')} 校验失败: {errs}")
    data = {"schema_version": SCHEMA_VERSION, "dataset_type": samples[0]["type"] if samples else None, "samples": samples}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return summarize(samples)


def load_dataset(path: str | os.PathLike) -> list[dict]:
    """加载数据集。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["samples"]


def summarize(samples: list[dict]) -> dict:
    """数据集统计：总量、长度分布、split 划分。"""
    n = len(samples)
    if n == 0:
        return {"samples": 0}
    lens = [len(s["text"]) for s in samples]
    lens.sort()
    splits = {}
    for s in samples:
        sp = (s.get("metadata") or {}).get("split", "train")
        splits[sp] = splits.get(sp, 0) + 1
    return {
        "samples": n,
        "total_chars": sum(lens),
        "text_len_min": lens[0],
        "text_len_max": lens[-1],
        "text_len_median": lens[n // 2],
        "splits": splits,
    }


if __name__ == "__main__":
    # 自测：schema 校验与保存/加载
    s1 = make_sample("pretrain_000001", "pretrain", text="Once upon a time...", metadata={"source": "TinyStories", "lang": "en"})
    s2 = make_sample("empathy_000001", "empathy", prompt="I lost my dog today.", response="I'm so sorry...", metadata={"source": "EmpatheticDialogues", "emotion": "sadness"})
    s3 = make_sample("role_000001", "role", prompt="你太笨了", response="哼，我劝你最好收回这句话。", metadata={"source": "custom_role", "role_name": "毒舌", "lang": "zh"})
    for s in (s1, s2, s3):
        errs = validate_sample(s)
        assert not errs, errs
    print("schema 校验通过")
    print("pretrain text:", s1["text"][:30])
    print("empathy text :", s2["text"].replace("\n", " | "))
    print("role text    :", s3["text"].replace("\n", " | "))
    import tempfile

    tmp = os.path.join(tempfile.gettempdir(), "memora_schema_test.json")
    stats = save_dataset([s1, s2, s3], tmp)
    assert load_dataset(tmp)[0]["id"] == "pretrain_000001"
    os.remove(tmp)
    print("保存/加载通过，统计:", stats)
    print("通过")

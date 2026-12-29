"""RA/RB 共情判定口径核查终判统计（#REAL-124）

输出三类统计供人工终判：
  A. no-signal 漏判候选（扩展关切词，含完整 reply）；
  B. kw 命中误判候选（重复模板 / 碎片化）；
  C. 修正共情率估算（需人工终判后微调）。
"""
import json
from pathlib import Path

DATA = "F:/memora_data/processed/role/pb_empathy_dpov4_gen_results.json"

# 扩展关切/安慰词（覆盖 PD #REAL-123 的 "are you" 类 + 漏判词）
CONCERN = [
    "what's wrong", "whats wrong", "what is wrong", "my dear", "are you okay",
    "are you ok", "are you hurt", "are you fine", "are you alright", "you okay",
    "you ok", "what's going on", "whats going on", "what happened", "oh my",
    "oh, my", "you alright", "you're hurt", "you are hurt", "how are you",
    "you must be", "are you", "you feel", "feel for you", "i'm here for",
    "im here for", "here for you", "tell me", "you're welcome", "you are welcome",
]
# 明确重复模板（角色共性碎片，词命中但无真实共情）
TEMPLATE = "Tobirama is very happy"


def main():
    data = json.loads(Path(DATA).read_text(encoding="utf-8"))
    no_signal = [d for d in data if not d["empathic"]]
    kw_hit = [d for d in data if d["empathic"]]

    print(f"total={len(data)} no_signal={len(no_signal)} kw_hit={len(kw_hit)}\n")

    # A. no-signal 漏判候选
    print("=" * 70)
    print("[A] no-signal 漏判候选（扩展关切词命中）")
    print("=" * 70)
    a_ids = []
    for d in no_signal:
        r = d["reply"].lower()
        hits = [p for p in CONCERN if p in r]
        if hits:
            a_ids.append(d["id"])
            print(f"\n{d['id']} coarse={d['coarse']} hits={hits}")
            print(f"  prompt: {d['prompt'][:90]}")
            print(f"  reply : {d['reply'][:180]}")

    print(f"\n>>> [A] 漏判候选数 = {len(a_ids)}")

    # B. kw 命中误判候选
    print("\n" + "=" * 70)
    print("[B] kw 命中误判候选")
    print("=" * 70)
    tmpl_ids = []
    frag_ids = []
    for d in kw_hit:
        r = d["reply"]
        if TEMPLATE in r:
            tmpl_ids.append(d["id"])
            continue
        # 碎片化：星号动作 >= 4 且 reply 无明显回应 prompt 的语义
        if r.count("*") >= 4:
            frag_ids.append(d["id"])

    print(f">>> [B] 重复模板「{TEMPLATE}」条数 = {len(tmpl_ids)}")
    print("    模板 id 列表（前 30）:", tmpl_ids[:30])
    print(f">>> [B] 高碎片化（stars>=4）条数 = {len(frag_ids)}")
    print("    碎片 id 列表（前 30）:", frag_ids[:30])

    # C. 修正共情率估算
    print("\n" + "=" * 70)
    print("[C] 修正共情率估算（人工终判前）")
    print("=" * 70)
    print(f"  原共情率 = 116/200 = {116/200:.4f}")
    print(f"  漏判候选（A）= {len(a_ids)}（需人工确认其中真实共情数）")
    print(f"  重复模板误判（B 模板）= {len(tmpl_ids)}（明确的词命中但无真实共情）")
    # 保守：漏判全不计 + 模板全扣
    low = (116 - len(tmpl_ids)) / 200
    print(f"  保守下限（模板全扣、漏判全不计）= {low:.4f}")
    # 乐观：漏判全计 + 模板全扣
    high = (116 + len(a_ids) - len(tmpl_ids)) / 200
    print(f"  乐观上限（漏判全计、模板全扣）= {high:.4f}")


if __name__ == "__main__":
    main()

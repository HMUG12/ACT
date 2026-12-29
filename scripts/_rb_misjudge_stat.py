"""RB 误判模式统计（佐证核查结论）"""
import json
from pathlib import Path

d = json.loads(Path("F:/memora_data/processed/role/pb_empathy_dpov4_gen_results.json").read_text(encoding="utf-8"))
kw = [s for s in d if s["empathic"]]
ns = [s for s in d if s["reason"] == "no-signal"]

print(f"kw 命中 = {len(kw)} 条；no-signal = {len(ns)} 条")
print("\n--- kw 命中侧误判模式 ---")
print(f"  'Tobirama is very happy' 模板句: {len([s for s in kw if 'Tobirama is very happy' in s['reply']])}")
print(f"  含 '*' 动作叙事标记: {len([s for s in kw if '*' in s['reply']])}")
print(f"  'sorry' 重复>=3次碎片: {len([s for s in kw if s['reply'].lower().count('sorry') >= 3])}")
print(f"  'no home' 角色碎片: {len([s for s in kw if 'no home' in s['reply']])}")
print(f"  'I look at you' 动作叙事: {len([s for s in kw if 'look at you' in s['reply'].lower()])}")

# 明确误判（至少命中上述任一明显碎片模式）
def is_clear_misjudge(s):
    r = s["reply"]
    if "Tobirama is very happy" in r:
        return True
    if "*" in r and "look at you" in r.lower():
        return True
    if r.lower().count("sorry") >= 3:
        return True
    if "no home" in r and "*" in r:
        return True
    return False

clear_mis = [s for s in kw if is_clear_misjudge(s)]
print(f"\n  明确误判（命中明显碎片模式）: {len(clear_mis)} / {len(kw)}")

print("\n--- no-signal 侧 ---")
print(f"  含 '*' 动作叙事: {len([s for s in ns if '*' in s['reply']])}")
print(f"  含 'no home' 碎片: {len([s for s in ns if 'no home' in s['reply']])}")
print(f"  含 'look at you': {len([s for s in ns if 'look at you' in s['reply'].lower()])}")
concern = [s for s in ns if "what's wrong" in s["reply"].lower() or "my dear" in s["reply"].lower()]
print(f"  含 'What's wrong'/'my dear' 关切词: {len(concern)}")

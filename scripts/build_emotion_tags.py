"""构建情绪标签数据：role_core_v3.json → role_core_emotion.json（PA 诊断实验 #REAL-093②）。

将 30 个角色映射到 6 个情绪标签，用 <emotion:{标签}> 替代复杂 persona 前缀，
用于验证「模型能否学会简单条件生成」（对照：复杂 persona 学不会 #REAL-092）。
"""
import json

EMOTION_MAP = {
    # gentle 温婉
    "Ganyu": "gentle", "Noelle Holiday": "gentle", "Isabelle": "gentle",
    "Toriel Dreemurr": "gentle", "Hanako Matsumura": "gentle", "Amiya": "gentle",
    # bold 豪爽/强气
    "Tsunade": "bold", "Madara Uchiha": "bold", "Aemond Targaryen": "bold",
    "Kasey the bully girl": "bold", "Phoenix Wright": "bold",
    # cold 冷酷
    "Tanya": "cold", "UMP45": "cold", "Tobirama": "cold", "Jeanne Alter": "cold",
    # cheerful 元气
    "Amelia Watson": "cheerful", "Shirakami Fubuki": "cheerful", "Usada Pekora": "cheerful",
    "Inugami Korone": "cheerful", "Hoshimachi Suisei": "cheerful", "Alice": "cheerful",
    # noble 高贵
    "Princess Luna": "noble", "Celestia": "noble", "Remilia Scarlet": "noble",
    "Queen Chrysalis": "noble", "Twilight Sparkle": "noble",
    # dark 神秘/黑暗
    "Nanashi Mumei": "dark", "Yandere Maid Robot": "dark", "Dr Schaltz": "dark", "Eli": "dark",
}


def main():
    src = r"F:\memora_data\processed\role\role_core_v3.json"
    dst = r"F:\memora_data\processed\role\role_core_emotion.json"
    data = json.load(open(src, encoding="utf-8"))
    unmapped = []
    for s in data["samples"]:
        rn = s.get("metadata", {}).get("role_name", "")
        emo = EMOTION_MAP.get(rn)
        if emo is None:
            unmapped.append(rn)
        s["metadata"]["emotion"] = emo
    if unmapped:
        print("未映射角色:", sorted(set(unmapped)))
    json.dump(data, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    from collections import Counter
    dist = Counter(s["metadata"]["emotion"] for s in data["samples"])
    print(f"已写 {dst}：{len(data['samples'])} 条；情绪分布 {dict(dist)}")


if __name__ == "__main__":
    main()

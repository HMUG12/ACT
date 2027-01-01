"""配对评测统计：usable 率、Wilson 95%CI、精确 McNemar 双尾检验。

只使用 Python 标准库，便于在任意机器离线运行。
输入是同一批题目的逐题标注 JSON（id 必须一一对应）：
  [{"id":"q01","subtask":"A_svg_illustration","usable":true}, ...]
或云端 eval JSON：
  {"results":[{"id":"q01","subtask":"...","verdict":{"usable_for_training":true}}, ...]}
"""
import argparse
import json
import math
from statistics import NormalDist


def _extract_usable(row):
    if "usable" in row:
        return bool(row["usable"])
    if "usable_for_training" in row:
        return bool(row["usable_for_training"])
    verdict = row.get("verdict")
    if isinstance(verdict, bool):
        return verdict
    if isinstance(verdict, dict):
        for key in ("usable_for_training", "usable", "passed"):
            if key in verdict and verdict[key] is not None:
                return bool(verdict[key])
    raise ValueError(f"记录缺少 usable/verdict: {row.get('id')}")


def load_annotations(path):
    data = json.loads(open(path, encoding="utf-8").read())
    if isinstance(data, dict):
        rows = None
        for key in ("results", "annotations", "items"):
            if isinstance(data.get(key), list):
                rows = data[key]
                break
        if rows is None:
            raise ValueError(f"{path}: 顶层对象里找不到 results/annotations/items 数组")
    elif isinstance(data, list):
        rows = data
    else:
        raise ValueError(f"{path}: 顶层必须是数组或带 results 的对象")

    out = {}
    for row in rows:
        if "id" not in row:
            raise ValueError(f"{path}: 存在缺少 id 的记录")
        qid = str(row["id"])
        if qid in out:
            raise ValueError(f"{path}: id 重复: {qid}")
        out[qid] = {
            "id": qid,
            "subtask": row.get("subtask") or "unknown",
            "usable": _extract_usable(row),
        }
    return out


def wilson_ci(k, n, confidence=0.95):
    """Wilson score 区间；n=0 时返回 (None, None)。"""
    if n <= 0:
        return None, None
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_p(b, c):
    """配对 McNemar 双尾精确 p：H0 下不一致对 b+c 各以 1/2 分到两侧。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def _summary(ids, a, b):
    n = len(ids)
    a_ok = sum(bool(a[i]["usable"]) for i in ids)
    b_ok = sum(bool(b[i]["usable"]) for i in ids)
    a_only = sum(1 for i in ids if a[i]["usable"] and not b[i]["usable"])
    b_only = sum(1 for i in ids if (not a[i]["usable"]) and b[i]["usable"])
    a_lo, a_hi = wilson_ci(a_ok, n)
    b_lo, b_hi = wilson_ci(b_ok, n)
    return {
        "n": n,
        "a": {
            "usable": a_ok,
            "rate": round(a_ok / n, 6) if n else None,
            "wilson95": [None if a_lo is None else round(a_lo, 6),
                         None if a_hi is None else round(a_hi, 6)],
        },
        "b": {
            "usable": b_ok,
            "rate": round(b_ok / n, 6) if n else None,
            "wilson95": [None if b_lo is None else round(b_lo, 6),
                         None if b_hi is None else round(b_hi, 6)],
        },
        "paired": {
            "b_a_only": a_only,
            "c_b_only": b_only,
            "discordant": a_only + b_only,
            "mcnemar_exact_p": round(exact_mcnemar_p(a_only, b_only), 12),
        },
    }


def compare(a, b, a_name="a", b_name="b"):
    ids_a, ids_b = set(a), set(b)
    if ids_a != ids_b:
        only_a = sorted(ids_a - ids_b)
        only_b = sorted(ids_b - ids_a)
        raise ValueError(f"两份标注 id 集合不一致：仅 a={only_a[:10]}，仅 b={only_b[:10]}")
    ids = sorted(ids_a)
    groups = {}
    for qid in ids:
        groups.setdefault(a[qid]["subtask"], []).append(qid)
    result = _summary(ids, a, b)
    result["inputs"] = {"a": a_name, "b": b_name}
    result["subtasks"] = {
        st: _summary(st_ids, a, b) for st, st_ids in sorted(groups.items())
    }
    return result


def _fmt_rate(obj):
    if obj["rate"] is None:
        return "n=0"
    lo, hi = obj["wilson95"]
    return (
        f"{obj['usable']}/{obj['n']} ({obj['rate'] * 100:.2f}%, Wilson95 "
        f"[{lo * 100:.1f}%, {hi * 100:.1f}%])"
    )


def print_summary(result):
    print(f"n={result['n']} | a={result['inputs']['a']} | b={result['inputs']['b']}")
    print(f"  A usable: {_fmt_rate({**result['a'], 'n': result['n']})}")
    print(f"  B usable: {_fmt_rate({**result['b'], 'n': result['n']})}")
    p = result["paired"]
    print(
        f"  discordant: b(a-only)={p['b_a_only']} c(b-only)={p['c_b_only']} "
        f"McNemar exact p={p['mcnemar_exact_p']}"
    )
    for st, row in result["subtasks"].items():
        print(f"  [{st}] n={row['n']} A={row['a']['usable']} B={row['b']['usable']} "
              f"b={row['paired']['b_a_only']} c={row['paired']['c_b_only']} "
              f"p={row['paired']['mcnemar_exact_p']}")


def self_test():
    cases = [
        (0, 10, 0.001953125),
        (5, 5, 1.0),
    ]
    ok = True
    for b, c, expect in cases:
        got = exact_mcnemar_p(b, c)
        passed = abs(got - expect) < 1e-15
        ok = ok and passed
        print(f"b={b} c={c} -> p={got} expect={expect} {'OK' if passed else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="配对 McNemar / Wilson 统计")
    ap.add_argument("--a", help="A 模型逐题标注 JSON")
    ap.add_argument("--b", help="B 模型逐题标注 JSON")
    ap.add_argument("--out", help="输出统计 JSON")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(self_test())
    if not args.a or not args.b:
        ap.error("需要 --a 和 --b（或使用 --self-test）")

    a = load_annotations(args.a)
    b = load_annotations(args.b)
    try:
        result = compare(a, b, args.a, args.b)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}")
    print_summary(result)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"SAVED {args.out}")


if __name__ == "__main__":
    main()

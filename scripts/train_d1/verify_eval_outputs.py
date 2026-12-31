"""对云端生成的验收样本跑本地 4-Gate 渲染验证器。"""
import argparse, json, re, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_verify as rv


def extract_code(text):
    text = text.strip()
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    if text.startswith("```"):
        return "\n".join(text.split("\n")[1:]).strip()
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    a = ap.parse_args()
    d = json.load(open(a.inp, encoding="utf-8"))
    n_ok = 0
    for i, r in enumerate(d["results"]):
        code = extract_code(r["output"])
        ext = ".html" if r["subtask"] in ("A_svg_animation", "A_webui_page") else ".svg"
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = (td / ("a" + ext)).resolve()
            if ext == ".html":
                low = code.lower()
                src.write_text(code if ("<html" in low or "<!doctype" in low)
                               else "<!doctype html><html><body>" + code + "</body></html>",
                               encoding="utf-8")
            else:
                src.write_text(code, encoding="utf-8")
            # 2026-12-31 修正：horizontal_only 只对 webui 生效（与蒸馏管线同口径），
            # 并把模型原始回复交给 code_complete 查截断/围栏
            rep = rv.verify_artifact(str(src), str((td / "v").resolve()), frames=6,
                                     write_report=False,
                                     layout_horizontal_only=(r["subtask"] == "A_webui_page"),
                                     raw_output=r["output"])
        v = rep.get("verdict") or {}
        ok = bool(v.get("usable_for_training"))
        n_ok += ok
        print(f"[{i+1}] {'PASS' if ok else 'FAIL'} {r['subtask']:20s} "
              f"status={v.get('status')} gates={v.get('failed_gates')} aux={v.get('aux_failed')} "
              f"code_len={len(code)}", flush=True)
    print(f"TOTAL {n_ok}/{len(d['results'])} usable | adapter={d.get('adapter')}")


if __name__ == "__main__":
    main()

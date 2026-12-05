#!/usr/bin/env python3
"""2 つの run（または参考値）を、同じ指標で並べる（M-3・M-4、説明資料の②④）。

使い方（evals/ で）:
    python tools/compare.py <run_id> --ref references/openai_new_method.yaml   # 段 4: OpenAI 版の参考値と比べる
    python tools/compare.py <run_id> --base <基準の run_id>                     # 段 7: 改善版をベースラインと比べる

- 出力は Markdown（標準出力）。件数と率を並べる（言語ごとの件数が少なく、1 件で率が大きく動くため）
- 参考値（--ref）に言語別の値が無いときは、全体の行だけを比べる
- 「悪くなった」の印は、取りこぼし・誤検知の件数が増えた行に付ける（M-4 の確かめ）。合否の判定はしない
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parents[1]
LANGS = ["ja", "en", "zh", "ar", "fr", "sw", "mixed", "全体"]


def load_run(run_id: str) -> tuple[str, dict]:
    r = yaml.safe_load((EVALS / "records" / f"{run_id}.yaml").read_text(encoding="utf-8"))
    return run_id, {"by_language": r["metrics"]["by_language"], "cost": (r["metrics"].get("cost_usd") or {}).get("per_post"),
                    "stability": (r["metrics"].get("stability") or {}).get("rate"),
                    "latency": r["metrics"].get("latency_sec") or {}}


def load_ref(path: Path) -> tuple[str, dict]:
    r = yaml.safe_load(path.read_text(encoding="utf-8"))
    by = dict(r.get("by_language") or {})
    o = r["overall"]
    by["全体"] = {"n": r.get("dataset_n"), "missed": o.get("missed"), "false_alarm": o.get("false_alarm"),
                "recall": o.get("recall"), "precision": o.get("precision"), "errors": None}
    return r.get("name", path.stem), {"by_language": by, "cost": o.get("cost_usd_per_post"), "stability": None, "latency": {}}


def f(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def delta(a, b, nd=3, worse_if_up=None):
    if a is None or b is None:
        return "—"
    d = b - a
    s = (f"{d:+.{nd}f}" if isinstance(d, float) else f"{d:+d}")
    if worse_if_up is True and d > 0 or worse_if_up is False and d < 0:
        s += " ▲悪化"
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ref", type=Path, help="参考値の YAML（references/）")
    g.add_argument("--base", help="比べる相手の run_id")
    a = ap.parse_args()
    base_name, base = load_ref(a.ref) if a.ref else load_run(a.base)
    name, cur = load_run(a.run_id)

    print(f"## 比較：{name}（今回）と {base_name}（基準）")
    print()
    print("| 言語 | 件数 | 取りこぼし（基準→今回） | 差 | 誤検知（基準→今回） | 差 | 再現率（基準→今回） | 差 | 適合率（基準→今回） | 差 | 判定の失敗（今回） |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for lang in LANGS:
        b, c = base["by_language"].get(lang), cur["by_language"].get(lang)
        if not c or not b:
            continue
        print("| " + " | ".join([
            lang, f(c.get("n")),
            f"{f(b.get('missed'))}→{f(c.get('missed'))}", delta(b.get("missed"), c.get("missed"), worse_if_up=True),
            f"{f(b.get('false_alarm'))}→{f(c.get('false_alarm'))}", delta(b.get("false_alarm"), c.get("false_alarm"), worse_if_up=True),
            f"{f(b.get('recall'))}→{f(c.get('recall'))}", delta(b.get("recall"), c.get("recall"), worse_if_up=False),
            f"{f(b.get('precision'))}→{f(c.get('precision'))}", delta(b.get("precision"), c.get("precision"), worse_if_up=False),
            f(c.get("errors")),
        ]) + " |")
    print()
    print(f"- 1 投稿の費用（USD）：{f(base['cost'], 6)} → {f(cur['cost'], 6)}")
    if cur["stability"] is not None:
        print(f"- 判定の安定性（今回、全回で同じ判定の割合）：{f(cur['stability'])}" +
              (f"（基準 {f(base['stability'])}）" if base["stability"] is not None else ""))
    if cur["latency"]:
        print(f"- 判定時間（今回）：中央値 {f(cur['latency'].get('p50'), 2)} 秒・95 パーセンタイル {f(cur['latency'].get('p95'), 2)} 秒")
    if a.ref and not (yaml.safe_load(a.ref.read_text(encoding='utf-8')).get("by_language")):
        print("- 基準には言語別の値が無いので、言語別の差は比べられない。言語別に比べるには、OpenAI 版を同じデータで"
              "自分で測る（exp/ref_openai_luna.yaml。費用は自己負担）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

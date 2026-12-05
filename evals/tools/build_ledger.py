#!/usr/bin/env python3
"""records/*.yaml から実験の一覧（experiments.md と experiments.yaml）を作り直す。一覧は手で書かない。直すのは records/ の方。

使い方（evals/ で）:  python tools/build_ledger.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parents[1]
RECORDS = EVALS / "records"


def fmt(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main() -> int:
    recs = [yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted(RECORDS.glob("*.yaml"))]
    recs.sort(key=lambda r: r.get("started", ""))
    rows = []
    for r in recs:
        m = r.get("metrics", {})
        al = (m.get("by_language") or {}).get("全体", {})
        rows.append({
            "run_id": r["run_id"], "experiment": r.get("experiment"), "parent": r.get("parent"),
            "model": (r.get("config", {}).get("provider") or {}).get("model"),
            "dirty": (r.get("git") or {}).get("dirty"),
            "n": al.get("n"), "missed": al.get("missed"), "false_alarm": al.get("false_alarm"),
            "errors": al.get("errors"), "recall": al.get("recall"), "precision": al.get("precision"),
            "recall_gap": (m.get("language_gap") or {}).get("recall_max_minus_min"),
            "stability": (m.get("stability") or {}).get("rate"),
            "cost_per_post": (m.get("cost_usd") or {}).get("per_post"),
            "latency_p50": (m.get("latency_sec") or {}).get("p50"),
            "latency_p95": (m.get("latency_sec") or {}).get("p95"),
            "hypothesis": r.get("hypothesis", ""), "verdict": r.get("verdict", ""),
            "revised_hypothesis": r.get("revised_hypothesis", ""),
        })
    (EVALS / "experiments.yaml").write_text(yaml.safe_dump(rows, allow_unicode=True, sort_keys=False), encoding="utf-8")

    lines = [
        "# 実験の一覧",
        "",
        "`python tools/build_ledger.py` で `records/` から作った生成物。手で書かない。",
        "全体の値（1 回目の判定）。言語別の値・安定性の内訳は各 run の `records/<run_id>.yaml`。`-dirty` の run は比較に使わない。",
        "",
        "| run_id | 親 | モデル | 件数 | 取りこぼし | 誤検知 | 失敗 | 再現率 | 適合率 | 言語間の再現率の差 | 安定性 | 1 投稿の費用（USD） | 判定時間 p50／p95（秒） |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in rows:
        lines.append("| " + " | ".join([
            x["run_id"], x["parent"] or "—", x["model"] or "—", fmt(x["n"]), fmt(x["missed"]), fmt(x["false_alarm"]),
            fmt(x["errors"]), fmt(x["recall"]), fmt(x["precision"]), fmt(x["recall_gap"]), fmt(x["stability"]),
            fmt(x["cost_per_post"], 6), f"{fmt(x['latency_p50'], 2)}／{fmt(x['latency_p95'], 2)}",
        ]) + " |")
    lines += ["", "## 仮説・判定・改訂した仮説", ""]
    for x in rows:
        lines += [f"### {x['run_id']}", "", f"- 仮説：{x['hypothesis'] or '（未記入）'}",
                  f"- 判定：{x['verdict'] or '（未記入）'}", f"- 改訂した仮説：{x['revised_hypothesis'] or '（未記入）'}", ""]
    (EVALS / "experiments.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(rows)} 件を experiments.md・experiments.yaml に書いた")
    return 0


if __name__ == "__main__":
    sys.exit(main())

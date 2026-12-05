#!/usr/bin/env python3
"""実験を 1 本回し、記録（records/<run_id>.yaml）を残す。kaggle-starter（beachcities/kaggle-starter）の実験管理の芯を、
promptfoo の評価に合わせて持ち込んだもの。

使い方（evals/ で）:
    python run_eval.py exp/000.yaml            # 本番の実行（記録を書く）
    python run_eval.py exp/000.yaml --debug 5  # 動作確認: 先頭の 5 件・1 回だけ。記録は書かない
    python run_eval.py exp/000.yaml --resume <run_id>   # 止まった実行の続き（EVAL_CACHE_DIR の結果を使う）

決まり（evals/EXPERIMENTS.md）:
- 判定の設定（方式・モデル・回数など）は exp/*.yaml にだけ書く。仮説（hypothesis）と比べる相手（parent）も、回す前に書く
- 回す前に commit する。未コミットの変更があると run_id に -dirty が付き、その run は比較・提出に使わない
- run_id = {実験名}-{git の sha 7 桁}[-dirty]-{設定のハッシュ 8 桁}。設定のハッシュには、判定の設定・プロンプトの中身・
  データセットの sha が入る。仮説・親・メモは入らない
- 記録には件数・率・時間・費用だけを書く。投稿の本文・id は書かない（結果の詳細は output/runs/<run_id>/。commit しない）
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

EVALS = Path(__file__).resolve().parent
REPO = EVALS.parent
PF = EVALS / "promptfoo"
RECORDS = EVALS / "records"
RUNS = PF / "output" / "runs"
PROMPTS = REPO / "lambda" / "app_inspect" / "services" / "data" / "prompts"
ARTICLES = REPO / "lambda" / "common" / "data" / "articles.json"

sys.path.insert(0, str(PF))
import summarize  # noqa: E402

COMPUTE_KEYS = ("provider", "repeat")  # 判定の結果を左右する設定（ハッシュに入れる）
HUMAN_KEYS = ("verdict", "revised_hypothesis")  # 回し直しても消さない欄


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def git_state() -> tuple[str, bool]:
    sha = git("rev-parse", "--short=7", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    return sha, dirty


def config_digest(exp: dict, dataset_sha: str) -> tuple[str, dict]:
    compute = {k: exp.get(k) for k in COMPUTE_KEYS}
    material = {
        "compute": compute,
        "prompts": {p.name: sha256_file(p) for p in sorted(PROMPTS.glob("*")) if p.is_file()},
        "articles": sha256_file(ARTICLES),
        "dataset": dataset_sha,
    }
    h = hashlib.sha256(json.dumps(material, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:8]
    return h, material


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def changed_from_parent(exp: dict, material: dict, parent_id: str | None) -> dict:
    if not parent_id:
        return {}
    p = RECORDS / f"{parent_id}.yaml"
    if not p.exists():
        return {"_note": f"親の記録 {parent_id} が records/ に無い"}
    parent = yaml.safe_load(p.read_text(encoding="utf-8"))
    mine = flatten({"config": {k: exp.get(k) for k in COMPUTE_KEYS}, "prompts": material["prompts"]})
    theirs = flatten({"config": parent.get("config", {}), "prompts": parent.get("prompt_sha256", {})})
    diff = {}
    for k in sorted(set(mine) | set(theirs)):
        if mine.get(k) != theirs.get(k):
            a, b = theirs.get(k), mine.get(k)
            if k.startswith("prompts."):
                a, b = (a or "")[:8], (b or "")[:8]
            diff[k] = {"from": a, "to": b}
    if parent.get("git", {}).get("sha") != git_state()[0]:
        diff["code"] = {"from": parent.get("git", {}).get("sha"), "to": git_state()[0]}
    return diff


def write_promptfoo_config(exp: dict, out_dir: Path, testcases: Path) -> Path:
    base = yaml.safe_load((PF / "promptfooconfig.yml").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(base)
    prov = exp["provider"]
    cfg["description"] = f"{base.get('description', '')} / {exp['name']}"
    cfg["providers"] = [{
        "id": f"file://{PF / 'provider.py'}",
        "label": prov.get("label") or f"{prov['mode']}:{prov.get('model', '')}",
        "config": {k: v for k, v in prov.items() if k != "label"},
    }]
    cfg["tests"] = [f"file://{testcases}"]
    path = out_dir / "promptfooconfig.yml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def metrics_from_results(results: Path) -> dict:
    runs = summarize.load_runs([results])
    first = runs[0]
    st = summarize.confusion(first)
    by_lang = {}
    for key in summarize.MAIN_LANGS + ["mixed", "全体"]:
        s = st.get(key)
        if not s:
            continue
        tp, fn, fp = s["tp"], s["fn"], s["fp"]
        by_lang[key] = {
            "n": s["n"], "missed": fn, "false_alarm": fp, "tp": tp, "errors": s["err"],
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall_errors_as_missed": round(tp / (tp + fn + s["err_pos"]), 4) if tp + fn + s["err_pos"] else None,
            "article_match": f"{s['art_ok']}/{s['art_n']}",
        }
    m: dict = {"by_language": by_lang, "repeats": len(runs)}
    recalls = [v["recall"] for k, v in by_lang.items() if k in summarize.MAIN_LANGS and v["recall"] is not None]
    precs = [v["precision"] for k, v in by_lang.items() if k in summarize.MAIN_LANGS and v["precision"] is not None]
    if recalls:
        m["language_gap"] = {"recall_max_minus_min": round(max(recalls) - min(recalls), 4),
                             "precision_max_minus_min": round(max(precs) - min(precs), 4) if precs else None}
    if len(runs) > 1:
        ids = set.intersection(*(set(r) for r in runs))
        same = sum(1 for i in ids if len({(r[i]["out"].get("error") is not None, r[i]["out"].get("is_violation")) for r in runs}) == 1)
        m["stability"] = {"same_all_runs": same, "n": len(ids), "rate": round(same / len(ids), 4) if ids else None,
                          "per_run": []}
        for r in runs:
            s = summarize.confusion(r)["全体"]
            m["stability"]["per_run"].append({"missed": s["fn"], "false_alarm": s["fp"], "errors": s["err"]})
    ok = [rec["out"] for rec in first.values() if not rec["out"].get("error")]
    lat = [o["latency_sec"] for o in ok if o.get("latency_sec") is not None]
    if lat:
        m["latency_sec"] = {"p50": round(statistics.median(lat), 3), "p95": round(summarize.pct(lat, 0.95), 3),
                            "max": round(max(lat), 3)}
    if ok:
        allr = [rec["out"] for r in runs for rec in r.values()]
        m["cost_usd"] = {
            "per_post": round(sum(o.get("cost_usd") or 0 for o in ok) / len(ok), 7),
            "total_all_runs": round(sum(o.get("cost_usd") or 0 for o in allr), 5),
            "monthly_30k_posts": round(sum(o.get("cost_usd") or 0 for o in ok) / len(ok) * 30000, 3),
        }
        methods: dict = {}
        for o in (rec["out"] for rec in first.values()):
            methods[o.get("method") or "失敗"] = methods.get(o.get("method") or "失敗", 0) + 1
        m["methods"] = methods
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=Path, help="exp/NNN.yaml")
    ap.add_argument("--dataset", type=Path, default=PF / "datasets" / "testcases.yaml",
                    help="load_dataset.py で作ったテストケース")
    ap.add_argument("--debug", type=int, metavar="N", help="先頭の N 件・1 回だけ回す。記録は書かない")
    ap.add_argument("--resume", metavar="RUN_ID", help="止まった実行の run_id。同じ条件か確かめてから続きを回す")
    ap.add_argument("--workers", type=int, help="同時に判定する数（設定のハッシュに入れない）")
    a = ap.parse_args()

    exp_path = (a.exp if a.exp.is_absolute() else Path.cwd() / a.exp).resolve()
    exp = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    exp.setdefault("name", exp_path.stem)
    exp.setdefault("repeat", 1)
    if not a.dataset.exists():
        print(f"テストケースが無い: {a.dataset}（先に promptfoo/load_dataset.py で作る）", file=sys.stderr)
        return 2
    dataset_sha = sha256_file(a.dataset)
    n_cases = len(yaml.safe_load(a.dataset.read_text(encoding="utf-8")))
    sha, dirty = git_state()
    cfg8, material = config_digest(exp, dataset_sha)
    run_id = f"{exp['name']}-{sha}{'-dirty' if dirty else ''}-{cfg8}"
    if a.debug:
        run_id += "-debug"
    if a.resume and a.resume != run_id:
        print(f"--resume {a.resume} は今の条件の run_id {run_id} と違う（コード・設定・データのどれかが変わった）", file=sys.stderr)
        return 2

    out_dir = RUNS / run_id
    if a.debug and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = write_promptfoo_config(exp, out_dir, a.dataset.resolve())
    results = out_dir / "results.json"

    env = dict(os.environ)
    env.setdefault("PROMPTFOO_PYTHON", sys.executable)
    env["PROMPTFOO_DISABLE_TELEMETRY"] = "1"
    env["EVAL_CACHE_DIR"] = str(out_dir / "cache")
    cmd = ["npx", "promptfoo", "eval", "-c", str(cfg_path), "--no-cache", "--no-share", "-o", str(results)]
    repeat = 1 if a.debug else int(exp["repeat"])
    if repeat > 1:
        cmd += ["--repeat", str(repeat)]
    if a.debug:
        cmd += ["--filter-first-n", str(a.debug)]
    workers = a.workers or exp["provider"].get("workers")
    if workers:
        cmd += ["-j", str(workers)]

    started = dt.datetime.now(dt.timezone.utc).astimezone()
    print(f"run_id: {run_id}" + ("（未コミットの変更あり。比較・提出に使わない）" if dirty else ""))
    print("実行: " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=PF, env=env)
    finished = dt.datetime.now(dt.timezone.utc).astimezone()
    # promptfoo は不合格（判定の誤り）があると 0 以外で終わる。結果のファイルがあれば集計に進む
    if not results.exists():
        print(f"結果のファイルができなかった（終了コード {proc.returncode}）。同じコマンドに --resume {run_id} を付けて続きを回せる",
              file=sys.stderr)
        return proc.returncode or 1

    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, str(PF / "summarize.py"), str(results), "--csv", str(out_dir / "summary.csv")],
                       cwd=PF, stdout=f, check=False)
    metrics = metrics_from_results(results)
    print(f"集計: {out_dir / 'summary.md'}")
    if a.debug:
        print("動作確認なので記録は書かない")
        return 0

    RECORDS.mkdir(parents=True, exist_ok=True)
    rec_path = RECORDS / f"{run_id}.yaml"
    old = yaml.safe_load(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
    record = {
        "run_id": run_id,
        "experiment": exp["name"],
        "hypothesis": exp.get("hypothesis", ""),
        "parent": exp.get("parent"),
        "changed": changed_from_parent(exp, material, exp.get("parent")),
        "config": {k: exp.get(k) for k in COMPUTE_KEYS},
        "prompt_sha256": material["prompts"],
        "git": {"sha": sha, "dirty": dirty},
        "dataset": {"n": n_cases, "sha256_8": dataset_sha[:8]},
        "started": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "elapsed_sec": int((finished - started).total_seconds()),
        "metrics": metrics,
        "notes": exp.get("notes", ""),
        "verdict": old.get("verdict", ""),
        "revised_hypothesis": old.get("revised_hypothesis", ""),
    }
    rec_path.write_text(yaml.safe_dump(record, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"記録: {rec_path.relative_to(REPO)}（verdict と revised_hypothesis は手で書く）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""評価のために、本番の判定のコード（lambda/ の ViolationDetector）をそのまま呼ぶ共通の部分。

provider.py（promptfoo のプロバイダー）から使う。本番のコードは変えずに、次のことを足す:

- 1 投稿ごとの API の呼び出し（種類・モデル・トークン数・時間・応答コード）の記録
- Decisions API の一時的なエラー（429・5xx）の再試行。評価の再現性のため、予備経路に切り替える前に同じ経路で
  再試行する。503 は OpenAI の資料で「Model temporarily overloaded」。Retry-After があればその秒数、
  無ければ RETRY_WAIT_SEC 待つ（https://developers.openai.com/api/docs/guides/error-codes ）。
  本番のコードは再試行しない（docs/requirements/issues.md の ISS-33）
- Decisions API の応答の記録（警告の確率と、条文の候補の上位 3 つ）。「違反なし」と判定すると本番のコードは
  条文を None にするので、取りこぼしの分析のために残す
- 判定の失敗の印。今のコードは判定の失敗を「違反なし」にし、理由が「LLM判定エラー」で始まる結果を返す（ISS-01）。
  評価では、これを "error" として「違反なし」と混ぜない
- プロンプトは作業ツリーの版を使う（プロンプトを書き換えて改善を評価できるように）。prompts_from_head=True のときだけ
  HEAD の版を使う（このリポジトリの作業ツリーの judge_violation.txt が壊れていることがあるため。ISS-22）
- mode=bedrock（PJT04 で追加）: Amazon Bedrock の Converse API で経路 B を通す（lambda/ の BedrockChatClient）。
  認証は AWS の標準の仕組み（AWS_PROFILE など）。呼び出しの記録・費用は OpenAI の chat と同じ形で残す
- 途中から再開できる（PJT04 で追加）: 環境変数 EVAL_CACHE_DIR があると、判定に成功した結果を 1 件ずつ
  そのディレクトリの JSONL に追記し、同じ条件（方式・モデル・プロンプト・投稿・何回目か）の判定は書いた結果を返す。
  Bedrock の 1 日のトークンの上限などで止まっても、同じ EVAL_CACHE_DIR でやり直せば続きから回る。判定の失敗は書かない
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "lambda") not in sys.path:
    sys.path.insert(0, str(REPO / "lambda"))

import requests  # noqa: E402
from openai import OpenAI  # noqa: E402

import app_inspect.services.violation_detector as vd  # noqa: E402
from app_inspect.services.bedrock_client import BedrockChatClient  # noqa: E402

MODELS = {"decisions": "gpt-6-luna", "luna": "gpt-6-luna", "llm_score": "gpt-4o-mini",
          "bedrock": "us.amazon.nova-lite-v1:0"}
ERROR_PREFIX = "LLM判定エラー"
TRANSIENT_STATUS = {429, 500, 502, 503, 504}
RETRY_WAIT_SEC = 3.0
MAX_TRANSIENT_RETRIES = 3

# USD / 100 万トークン（docs/research/20261013_detection_model_migration.md の 6.2）
PRICES = {
    ("decisions", "gpt-6-luna"): {"in": 0.10, "cached": 0.10, "out": 0.0},
    ("chat", "gpt-6-luna"): {"in": 0.10, "cached": 0.01, "out": 0.50},
    ("chat", "gpt-4o-mini"): {"in": 0.15, "cached": 0.075, "out": 0.60},
    # Amazon Nova（オンデマンド、US のリージョン）。要確認: 講座の AWS 環境で使うリージョン・推論プロファイルの単価を
    # https://aws.amazon.com/bedrock/pricing/ で確かめて直す。us. の推論プロファイルは元のリージョンと同じ単価の想定
    ("chat", "us.amazon.nova-micro-v1:0"): {"in": 0.035, "cached": 0.035, "out": 0.14},
    ("chat", "us.amazon.nova-lite-v1:0"): {"in": 0.06, "cached": 0.06, "out": 0.24},
    ("chat", "amazon.nova-micro-v1:0"): {"in": 0.035, "cached": 0.035, "out": 0.14},
    ("chat", "amazon.nova-lite-v1:0"): {"in": 0.06, "cached": 0.06, "out": 0.24},
}

_tl = threading.local()


def _calls() -> list:
    if not hasattr(_tl, "calls"):
        _tl.calls = []
    return _tl.calls


class _Completions:
    def __init__(self, real):
        self._real = real

    def create(self, **kw):
        t0 = time.time()
        resp = self._real.create(**kw)
        u = resp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        _calls().append({"api": "chat", "model": kw.get("model"), "in": u.prompt_tokens, "cached": cached,
                         "out": u.completion_tokens, "sec": round(time.time() - t0, 3)})
        return resp


class _Chat:
    def __init__(self, real):
        self.completions = _Completions(real.completions)


class RecordingClient:
    """openai.OpenAI（または BedrockChatClient）の代わり。ViolationDetector は api_key と chat.completions.create だけを使う"""

    def __init__(self, real):
        self._real = real
        self.api_key = real.api_key
        self.chat = _Chat(real.chat)


_real_post = requests.post


def _retry_wait(resp) -> float:
    try:
        return max(float(resp.headers.get("Retry-After", "")), RETRY_WAIT_SEC)
    except (TypeError, ValueError):
        return RETRY_WAIT_SEC


def _decisions_summary(data: dict) -> dict:
    out = {}
    for ans in data.get("answers", []) or []:
        probs = sorted(ans.get("probabilities", []) or [], key=lambda p: p.get("probability", 0.0), reverse=True)
        if ans.get("name") == "verdict":
            out["p_warn"] = next((p.get("probability") for p in probs if p.get("value") == "warn"), None)
        elif ans.get("name") == "article":
            out["article_top3"] = [[p.get("value"), round(float(p.get("probability", 0.0)), 4)] for p in probs[:3]]
    return out


def _recording_post(url, *args, **kw):
    resp = None
    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        t0 = time.time()
        resp = _real_post(url, *args, **kw)
        rec = {"api": "decisions", "model": vd.DECISIONS_MODEL, "in": 0, "cached": 0, "out": 0,
               "sec": round(time.time() - t0, 3), "status": resp.status_code}
        try:
            data = resp.json()
            u = data.get("usage", {}) or {}
            rec["in"] = u.get("input_tokens", 0) or 0
            rec["cached"] = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
            if resp.status_code == 200:
                rec.update(_decisions_summary(data))
        except Exception:
            pass
        _calls().append(rec)
        if resp.status_code not in TRANSIENT_STATUS or attempt == MAX_TRANSIENT_RETRIES:
            return resp
        wait = _retry_wait(resp)
        rec["retry_wait_sec"] = wait
        time.sleep(wait)
    return resp


_orig_load_prompt = vd._load_prompt
_head_cache: dict[str, str] = {}


def _head_prompt(filename: str, default: str = "") -> str:
    if filename not in _head_cache:
        r = subprocess.run(
            ["git", "-C", str(REPO), "show", f"HEAD:lambda/app_inspect/services/data/prompts/{filename}"],
            capture_output=True, text=True)
        _head_cache[filename] = r.stdout if r.returncode == 0 else ""
    return _head_cache[filename] or _orig_load_prompt(filename, default)


def install_patches(prompts_from_head: bool = False) -> None:
    vd.requests.post = _recording_post
    vd._load_prompt = _head_prompt if prompts_from_head else _orig_load_prompt


def load_api_key() -> str:
    """OPENAI_API_KEY（環境変数）か、リポジトリの .env の LLM_API_KEY（開発用のキー）。値は表示しない"""
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    env = REPO / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("LLM_API_KEY="):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
    raise RuntimeError("OPENAI_API_KEY（または .env の LLM_API_KEY）がありません")


_clients: dict = {}
_client_lock = threading.Lock()


def get_client(prompts_from_head: bool = False, mode: str = "decisions") -> RecordingClient:
    kind = "bedrock" if mode == "bedrock" else "openai"
    with _client_lock:
        if kind not in _clients:
            install_patches(prompts_from_head)
            if kind == "bedrock":
                _clients[kind] = RecordingClient(BedrockChatClient())
            else:
                _clients[kind] = RecordingClient(OpenAI(api_key=load_api_key(), max_retries=2, timeout=60))
    return _clients[kind]


# ---- 途中からの再開（EVAL_CACHE_DIR） ----

_PROMPT_FILES = ("judge_decision.txt", "article_guide.txt", "judge_decision_chat_output.txt", "judge_article.txt",
                 "judge_violation.txt")
_cache_lock = threading.Lock()
_cache: dict | None = None
_occurrence: dict = {}


def _prompts_digest(prompts_from_head: bool) -> str:
    h = hashlib.sha256()
    for f in _PROMPT_FILES:
        txt = _head_prompt(f) if prompts_from_head else _orig_load_prompt(f)
        h.update(f.encode() + b"\0" + (txt or "").encode("utf-8") + b"\0")
    return h.hexdigest()[:16]


def _cache_path() -> Path | None:
    d = os.environ.get("EVAL_CACHE_DIR")
    return Path(d) / "judgments.jsonl" if d else None


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = {}
        p = _cache_path()
        if p and p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    _cache[rec["key"]] = rec["result"]
                except (ValueError, KeyError):
                    continue  # 書きかけの行（止まったときの最後の 1 行）は捨てる
    return _cache


def _cache_key(text: str, mode: str, model: str, prompts_from_head: bool, repeat_index: int | None) -> str:
    base = hashlib.sha256("\0".join([mode, model, _prompts_digest(prompts_from_head), text]).encode("utf-8")).hexdigest()
    if repeat_index is not None:
        k = int(repeat_index)  # promptfoo の --repeat の何回目か（provider の context の repeatIndex）
    else:
        with _cache_lock:  # promptfoo の外から呼ぶとき。同じプロセスの中での何回目か
            k = _occurrence.get(base, 0)
            _occurrence[base] = k + 1
    return f"{base}:{k}"


def _cache_put(key: str, result: dict) -> None:
    p = _cache_path()
    if not p:
        return
    with _cache_lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size:
            with open(p, "rb") as fb:  # 止まったときの書きかけの行の後ろに続けて書かない
                fb.seek(-1, os.SEEK_END)
                needs_nl = fb.read(1) != b"\n"
        else:
            needs_nl = False
        with open(p, "a", encoding="utf-8") as f:
            if needs_nl:
                f.write("\n")
            f.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        _load_cache()[key] = result


def cost_of(calls: list[dict]) -> float:
    total = 0.0
    for c in calls:
        p = PRICES.get((c.get("api"), c.get("model")))
        if not p:
            continue
        cached = c.get("cached", 0) or 0
        total += ((c.get("in", 0) - cached) * p["in"] + cached * p["cached"] + c.get("out", 0) * p["out"]) / 1e6
    return total


def detect(text: str, mode: str = "decisions", model: str | None = None, retries: int = 2,
           prompts_from_head: bool = False, repeat_index: int | None = None) -> dict:
    """本番の ViolationDetector で 1 投稿を判定し、評価用の結果を返す（判定の失敗は error に入る）"""
    model = model or MODELS[mode]
    client = get_client(prompts_from_head, mode)
    key = None
    if _cache_path():
        key = _cache_key(text, mode, model, prompts_from_head, repeat_index)
        with _cache_lock:
            hit = _load_cache().get(key)
        if hit is not None:
            return {**hit, "cached_result": True}
    last_err = ""
    calls: list = []
    for attempt in range(retries + 1):
        _tl.calls = []
        det = vd.ViolationDetector(openai_client=client, judge_model=model, detection_mode=mode)
        t0 = time.time()
        try:
            res = det.detect(text)
        except Exception as e:  # detect は通常は例外を外に出さないが、念のため
            last_err, calls = f"exception: {e}", list(_tl.calls)
            continue
        sec = round(time.time() - t0, 3)
        calls = list(_tl.calls)
        if res.reason.startswith(ERROR_PREFIX):
            last_err = res.reason[:300]
            continue
        dec = next((c for c in calls if c.get("api") == "decisions" and c.get("status") == 200), {})
        result = {"error": None, "is_violation": bool(res.is_violation), "article_id": res.article_id,
                "confidence": res.confidence, "method": res.method, "latency_sec": sec,
                "attempts": attempt + 1, "p_warn": dec.get("p_warn"), "article_top3": dec.get("article_top3"),
                "calls": calls, "cost_usd": round(cost_of(calls), 7)}
        if key:
            _cache_put(key, result)
        return result
    return {"error": last_err, "is_violation": None, "article_id": None, "confidence": None, "method": None,
            "latency_sec": None, "attempts": retries + 1, "p_warn": None, "article_top3": None,
            "calls": calls, "cost_usd": round(cost_of(calls), 7)}

"""評価の台本（evals/promptfoo/harness.py）の、Bedrock の判定と途中からの再開（EVAL_CACHE_DIR）のテスト。API は呼ばない。"""
import importlib
import json
import sys
from pathlib import Path

import pytest

from app_inspect.services.bedrock_client import BedrockChatClient

EVALS_PF = Path(__file__).resolve().parents[2] / "evals" / "promptfoo"


class CountingRuntime:
    """本文に VIOLATE があれば warn。呼ばれた回数を数える"""

    def __init__(self):
        self.calls = 0

    def converse(self, **req):
        self.calls += 1
        text = req["messages"][0]["content"][0]["text"]
        name = req["toolConfig"]["tools"][0]["toolSpec"]["name"]
        if name == "article_choice":
            payload = {"article_id": "11-xiii", "reason": "r"}
        else:
            payload = {"decision": "warn" if "VIOLATE" in text else "safe", "candidates": ["11-xiii"], "reason": "r"}
        return {"output": {"message": {"content": [{"toolUse": {"name": name, "input": payload}}]}},
                "usage": {"inputTokens": 1000, "outputTokens": 10, "totalTokens": 1010}}


@pytest.fixture
def harness(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EVALS_PF))
    monkeypatch.setenv("EVAL_CACHE_DIR", str(tmp_path / "cache"))
    sys.modules.pop("harness", None)
    h = importlib.import_module("harness")
    rt = CountingRuntime()
    monkeypatch.setattr(h, "get_client", lambda prompts_from_head=False, mode="decisions": h.RecordingClient(BedrockChatClient(runtime=rt)))
    yield h, rt, tmp_path / "cache" / "judgments.jsonl"
    sys.modules.pop("harness", None)


def test_bedrock_detect_records_tokens_and_cost(harness):
    h, rt, _ = harness
    r = h.detect("架空の投稿 VIOLATE", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=0)
    assert r["error"] is None and r["is_violation"] is True and r["method"] == "Bedrock"
    assert sum(c["in"] for c in r["calls"]) == 2000  # 1 段目と条文の選択
    assert r["cost_usd"] > 0


def test_cache_distinguishes_repeats_and_resumes(harness):
    h, rt, cache = harness
    for k in range(3):
        h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=k)
    assert rt.calls == 3
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 3
    # 止まった後のやり直し（プロセスが替わった想定で読み込み直す）: 同じ回の判定は呼ばずに書いた結果を返す
    h._cache = None
    r = h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=1)
    assert r.get("cached_result") is True
    assert rt.calls == 3
    # まだ回していない回は呼ぶ
    h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=3)
    assert rt.calls == 4


def test_cache_key_changes_with_model(harness):
    h, rt, _ = harness
    h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=0)
    h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-micro-v1:0", repeat_index=0)
    assert rt.calls == 2


def test_broken_last_line_is_ignored(harness):
    h, rt, cache = harness
    h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=0)
    with open(cache, "a", encoding="utf-8") as f:
        f.write('{"key": "書きかけ')
    h._cache = None
    r = h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=0)
    assert r.get("cached_result") is True
    json.loads(cache.read_text(encoding="utf-8").splitlines()[0])


def test_new_result_after_broken_line_starts_on_new_line(harness):
    h, rt, cache = harness
    h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=0)
    with open(cache, "a", encoding="utf-8") as f:
        f.write('{"key": "書きかけ')
    h._cache = None
    h.detect("架空の投稿", mode="bedrock", model="us.amazon.nova-lite-v1:0", repeat_index=1)
    lines = cache.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    json.loads(lines[2])  # 新しい結果は壊れていない

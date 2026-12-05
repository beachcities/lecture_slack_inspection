"""Bedrock（Converse API）への差し替えのテスト。boto3 は呼ばず、偽の bedrock-runtime を渡す。"""
import json

import pytest

from app_inspect.services.bedrock_client import (
    BedrockChatClient,
    _clean_schema,
    _extract_json_text,
)
from app_inspect.services.violation_detector import ViolationDetector


ARTICLES = {
    "articles": [
        {"id": "11-v", "article": "第11条(v)", "content": "宗教・マルチ商法等の勧誘行為", "category": "勧誘行為"},
        {"id": "11-xiii", "article": "第11条(xiii)", "content": "外部コミュニティへの勧誘や宣伝広告", "category": "宣伝・勧誘"},
        {"id": "11-xvi", "article": "第11条(xvi)", "content": "その他不適切な行為", "category": "不適切行為"},
    ]
}


class FakeRuntime:
    """bedrock-runtime の converse だけを持つ偽物。responses を順に返し、受けた要求を残す"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def converse(self, **req):
        self.requests.append(req)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def tool_response(name, payload, tin=100, tout=20):
    return {
        "output": {"message": {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": name, "input": payload}}]}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": tin, "outputTokens": tout, "totalTokens": tin + tout},
        "metrics": {"latencyMs": 123},
    }


def text_response(text, tin=50, tout=10):
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": tin, "outputTokens": tout, "totalTokens": tin + tout},
    }


@pytest.fixture
def articles_file(tmp_path):
    p = tmp_path / "articles.json"
    p.write_text(json.dumps(ARTICLES, ensure_ascii=False), encoding="utf-8")
    return str(p)


def test_clean_schema_keeps_only_supported_top_level_keys():
    schema = {
        "type": "object",
        "properties": {"decision": {"type": "string", "enum": ["warn", "safe"]},
                       "nested": {"type": "object", "properties": {}, "additionalProperties": False}},
        "required": ["decision"],
        "additionalProperties": False,
        "strict": True,
    }
    out = _clean_schema(schema)
    assert set(out) == {"type", "properties", "required"}
    assert out["properties"]["decision"]["enum"] == ["warn", "safe"]
    assert "additionalProperties" not in out["properties"]["nested"]


@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('前置き ```json\n{"a": 2}\n``` 後書き', {"a": 2}),
    ('結果は {"a": 3} です', {"a": 3}),
    ("JSON ではない", {}),
])
def test_extract_json_text(text, expected):
    assert json.loads(_extract_json_text(text)) == expected


def test_json_schema_becomes_forced_tool_and_usage_is_mapped():
    rt = FakeRuntime([tool_response("warn_decision_cands", {"decision": "warn", "candidates": ["11-v"], "reason": "r"})])
    client = BedrockChatClient(runtime=rt, default_model="us.amazon.nova-lite-v1:0")
    resp = client.chat.completions.create(
        model="us.amazon.nova-micro-v1:0",
        messages=[{"role": "user", "content": "判定して"}],
        response_format={"type": "json_schema", "json_schema": {
            "name": "warn_decision_cands", "strict": True,
            "schema": {"type": "object", "properties": {"decision": {"type": "string"}}, "required": ["decision"],
                       "additionalProperties": False}}},
    )
    req = rt.requests[0]
    assert req["modelId"] == "us.amazon.nova-micro-v1:0"
    assert req["toolConfig"]["toolChoice"] == {"tool": {"name": "warn_decision_cands"}}
    assert "additionalProperties" not in req["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert req["inferenceConfig"]["temperature"] == 0.0
    assert json.loads(resp.choices[0].message.content)["decision"] == "warn"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (100, 20)


def test_missing_tool_use_falls_back_to_json_in_text():
    rt = FakeRuntime([text_response('```json\n{"decision": "safe"}\n```')])
    client = BedrockChatClient(runtime=rt)
    resp = client.chat.completions.create(
        messages=[{"role": "user", "content": "x"}],
        response_format={"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}}},
    )
    assert json.loads(resp.choices[0].message.content) == {"decision": "safe"}
    assert rt.requests[0]["modelId"] == client.default_model


def test_detector_bedrock_mode_warn_uses_route_b_and_article_choice(articles_file):
    rt = FakeRuntime([
        tool_response("warn_decision_cands", {"decision": "warn", "candidates": ["11-xiii", "11-v"], "reason": "勧誘"}),
        tool_response("article_choice", {"article_id": "11-xiii", "reason": "外部への勧誘"}),
    ])
    det = ViolationDetector(openai_client=BedrockChatClient(runtime=rt), judge_model="us.amazon.nova-lite-v1:0",
                            articles_path=articles_file, detection_mode="bedrock")
    res = det.detect("架空の投稿")
    assert res.is_violation is True
    assert res.method == "Bedrock"
    assert res.article_id == "11-xiii"
    assert len(rt.requests) == 2  # 1 段目（warn/safe と候補）と 2 段目（条文の選択）


def test_detector_bedrock_mode_safe_has_no_second_call(articles_file):
    rt = FakeRuntime([tool_response("warn_decision_cands", {"decision": "safe", "candidates": ["11-xvi"], "reason": "問題なし"})])
    det = ViolationDetector(openai_client=BedrockChatClient(runtime=rt), judge_model="us.amazon.nova-micro-v1:0",
                            articles_path=articles_file, detection_mode="bedrock")
    res = det.detect("架空の投稿")
    assert res.is_violation is False
    assert res.article_id is None
    assert len(rt.requests) == 1


def test_detector_bedrock_mode_api_error_is_marked_as_llm_error(articles_file):
    rt = FakeRuntime([RuntimeError("ThrottlingException")])
    det = ViolationDetector(openai_client=BedrockChatClient(runtime=rt), judge_model="us.amazon.nova-lite-v1:0",
                            articles_path=articles_file, detection_mode="bedrock")
    res = det.detect("架空の投稿")
    # 本番のコードの既存の扱い（ISS-01）: 判定の失敗は「違反なし」＋理由が「LLM判定エラー」で始まる。評価では失敗として別に数える
    assert res.is_violation is False
    assert res.reason.startswith("LLM判定エラー")


def test_auto_mode_resolves_nova_model_to_bedrock(articles_file):
    det = ViolationDetector(openai_client=BedrockChatClient(runtime=FakeRuntime([])),
                            judge_model="us.amazon.nova-lite-v1:0", articles_path=articles_file, detection_mode="auto")
    assert det.detection_mode == "bedrock"


def test_handler_uses_bedrock_client_when_llm_provider_is_bedrock(mocker, monkeypatch):
    from types import SimpleNamespace

    import app_inspect.handler as h

    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    fake_client = SimpleNamespace(default_model="us.amazon.nova-lite-v1:0")
    mocker.patch.object(h, "BedrockChatClient", return_value=fake_client)
    openai_ctor = mocker.patch.object(h, "OpenAI")
    run = mocker.patch.object(h, "run_moderation", return_value=SimpleNamespace())
    mocker.patch.object(h, "emit_metric")
    mocker.patch.object(h, "log_info")
    cfg = SimpleNamespace(use_mock_openai=False, openai_api_key="", openai_model="gpt-6-luna")
    notion = SimpleNamespace(query_workspace_page_id=lambda team_id: None)
    h._build_moderation_executor({}, cfg, notion, "T1")("架空の投稿")
    openai_ctor.assert_not_called()
    assert run.call_args.args[0] is fake_client
    assert run.call_args.args[1] == "us.amazon.nova-lite-v1:0"

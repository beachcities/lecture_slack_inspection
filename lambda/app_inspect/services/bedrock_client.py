"""Amazon Bedrock（Converse API）を、ViolationDetector から OpenAI のクライアントと同じ形で呼ぶための薄い層。

ViolationDetector の経路 B（_judge_by_chat_pipeline）と条文の選択（_choose_article）は、
`client.chat.completions.create(model=..., messages=[...], response_format=...)` だけを使い、
戻り値の `choices[0].message.content`（JSON の文字列）と `usage` を読む。
このモジュールは、その呼び出しを Bedrock の Converse API に置き換える。

- response_format が json_schema のときは、そのスキーマを 1 つのツールとして渡し、toolChoice でそのツールを
  必ず呼ばせる（Amazon Nova の構造化出力のやり方。https://docs.aws.amazon.com/nova/latest/userguide/tool-use-definition.html ）。
  Nova のツールのスキーマは JsonSchema の一部だけに対応し、最上位は type・properties・required だけを受け付けるので、
  strict・additionalProperties などは外して渡す
- ツールが返らなかったときは、本文の中の JSON を拾う（壊れていれば空の dict の JSON を返し、呼び出し側の
  既定の扱いに任せる）
- temperature は既定で 0（同じ投稿に同じ判定を返しやすくする。Nova の資料もツール呼び出しには 0 を勧めている）
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

DEFAULT_REGION = "us-east-1"
DEFAULT_MODEL_ID = "us.amazon.nova-lite-v1:0"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.0

_TOP_LEVEL_KEYS = ("type", "properties", "required")
_DROP_KEYS = ("additionalProperties", "strict", "$schema", "title")


def _clean_schema(schema: Any, top: bool = True) -> Any:
    """Nova のツールのスキーマに合わせる（最上位は type・properties・required だけ。入れ子から strict などを外す）"""
    if isinstance(schema, dict):
        out = {k: _clean_schema(v, top=False) for k, v in schema.items() if k not in _DROP_KEYS}
        if top:
            out = {k: out[k] for k in _TOP_LEVEL_KEYS if k in out}
            out.setdefault("type", "object")
        return out
    if isinstance(schema, list):
        return [_clean_schema(x, top=False) for x in schema]
    return schema


def _extract_json_text(text: str) -> str:
    """本文から JSON の部分を拾う（```json ... ``` の囲みや前後の文を外す）"""
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    else:
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            s = s[i : j + 1]
    try:
        json.loads(s)
        return s
    except (ValueError, TypeError):
        return "{}"


# ---- OpenAI の応答の形（ViolationDetector とテストが読む属性だけ） ----

@dataclass
class _Message:
    content: str
    role: str = "assistant"


@dataclass
class _Choice:
    message: _Message
    finish_reason: Optional[str] = None
    index: int = 0


@dataclass
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_tokens_details: Any = None


@dataclass
class ChatCompletion:
    choices: list
    usage: _Usage
    model: str = ""
    latency_ms: Optional[int] = None
    raw: dict = field(default_factory=dict, repr=False)


class _Completions:
    def __init__(self, owner: "BedrockChatClient"):
        self._owner = owner

    def create(self, *, model: Optional[str] = None, messages: list, response_format: Optional[dict] = None,
               temperature: Optional[float] = None, max_tokens: Optional[int] = None, **_ignored) -> ChatCompletion:
        return self._owner._converse(model=model, messages=messages, response_format=response_format,
                                     temperature=temperature, max_tokens=max_tokens)


class _Chat:
    def __init__(self, owner: "BedrockChatClient"):
        self.completions = _Completions(owner)


class BedrockChatClient:
    """openai.OpenAI の代わりに ViolationDetector へ渡すクライアント。

    runtime: boto3 の bedrock-runtime のクライアント（テストでは偽物を渡す）。省略時は boto3 で作る
    """

    api_key = ""  # Decisions API は使わない（mode=bedrock は経路 B だけを通る）

    def __init__(self, runtime: Any = None, region_name: Optional[str] = None, default_model: Optional[str] = None,
                 temperature: Optional[float] = None, max_tokens: Optional[int] = None):
        self.region_name = region_name or os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION") or DEFAULT_REGION
        self.default_model = default_model or os.environ.get("BEDROCK_MODEL_ID") or DEFAULT_MODEL_ID
        self.temperature = DEFAULT_TEMPERATURE if temperature is None else float(temperature)
        self.max_tokens = max_tokens or DEFAULT_MAX_TOKENS
        if runtime is None:
            import boto3
            from botocore.config import Config

            runtime = boto3.client(
                "bedrock-runtime",
                region_name=self.region_name,
                config=Config(retries={"max_attempts": 6, "mode": "adaptive"}, read_timeout=60),
            )
        self._runtime = runtime
        self.chat = _Chat(self)

    def _converse(self, *, model, messages, response_format, temperature, max_tokens) -> ChatCompletion:
        system = [{"text": m["content"]} for m in messages if m.get("role") == "system"]
        conv = [
            {"role": m["role"], "content": [{"text": m["content"]}]}
            for m in messages if m.get("role") in ("user", "assistant")
        ]
        req: dict = {
            "modelId": model or self.default_model,
            "messages": conv,
            "inferenceConfig": {
                "temperature": self.temperature if temperature is None else float(temperature),
                "maxTokens": max_tokens or self.max_tokens,
            },
        }
        if system:
            req["system"] = system

        tool_name = None
        if response_format and response_format.get("type") == "json_schema":
            js = response_format.get("json_schema") or {}
            tool_name = re.sub(r"[^A-Za-z0-9_-]", "_", js.get("name") or "structured_output")[:64]
            req["toolConfig"] = {
                "tools": [{"toolSpec": {
                    "name": tool_name,
                    "description": "Return the answer in this structure.",
                    "inputSchema": {"json": _clean_schema(js.get("schema") or {"type": "object"})},
                }}],
                "toolChoice": {"tool": {"name": tool_name}},
            }

        t0 = time.time()
        resp = self._runtime.converse(**req)
        latency_ms = int((time.time() - t0) * 1000)

        blocks = ((resp.get("output") or {}).get("message") or {}).get("content") or []
        content = None
        if tool_name:
            for b in blocks:
                tu = b.get("toolUse")
                if tu and tu.get("name") == tool_name:
                    content = json.dumps(tu.get("input") or {}, ensure_ascii=False)
                    break
        text = "".join(b.get("text", "") for b in blocks if "text" in b)
        if content is None:
            content = _extract_json_text(text) if response_format else text

        u = resp.get("usage") or {}
        usage = _Usage(prompt_tokens=int(u.get("inputTokens", 0) or 0),
                       completion_tokens=int(u.get("outputTokens", 0) or 0),
                       total_tokens=int(u.get("totalTokens", 0) or 0))
        return ChatCompletion(
            choices=[_Choice(message=_Message(content=content), finish_reason=resp.get("stopReason"))],
            usage=usage, model=req["modelId"],
            latency_ms=(resp.get("metrics") or {}).get("latencyMs", latency_ms), raw=resp,
        )

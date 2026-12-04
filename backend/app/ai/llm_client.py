"""Chat client for a local Ollama server (GGUF Q4 models), plus a scripted fake for tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import httpx

from app.config import get_settings


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class LLMReply:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # [{"name": str, "arguments": dict}]


class LLMClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None, schema: dict | None = None) -> LLMReply: ...


class OllamaClient:
    def __init__(self, url: str | None = None, model: str | None = None, timeout: float | None = None):
        s = get_settings()
        self.url, self.model, self.timeout = url or s.ollama_url, model or s.llm_model, timeout or s.llm_timeout_s

    def chat(self, messages: list[dict], tools: list[dict] | None = None, schema: dict | None = None) -> LLMReply:
        body: dict = {"model": self.model, "messages": messages, "stream": False, "options": {"temperature": 0.2}}
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema  # constrained decoding to this JSON schema
        try:
            r = httpx.post(f"{self.url}/api/chat", json=body, timeout=self.timeout)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMUnavailable(str(e)) from e
        msg = r.json()["message"]
        calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments", {})} for c in msg.get("tool_calls") or []]
        return LLMReply(content=msg.get("content", ""), tool_calls=calls)


class ScriptedLLM:
    """Returns queued replies in order; records what it was asked. For tests."""

    def __init__(self, replies: list[LLMReply]):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, tools=None, schema=None) -> LLMReply:
        self.calls.append({"messages": messages, "tools": tools, "schema": schema})
        return self.replies.pop(0) if self.replies else LLMReply(content="")


def get_llm() -> LLMClient:
    return OllamaClient()

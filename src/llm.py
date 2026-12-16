"""Local LLM client.

Talks to any OpenAI-compatible local server (LM Studio by default) using the
settings in config.yaml. No external API is ever called: base_url points at
localhost.

Phase 1: `chat()` plus a trivial `get_time` tool to prove tool calling works.
The full tool-call loop comes in Phase 5.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Any

from openai import OpenAI

from src.config import load_config

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_NO_THINK_PREFILL = {"role": "assistant", "content": "<think>\n\n</think>\n\n"}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: Any = None          # the SDK message, to append back into history
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    cfg = load_config()["llm"]
    # No silent retries: a slow local model should fail fast, not wait 3x the timeout.
    return OpenAI(
        base_url=cfg["base_url"], api_key=cfg["api_key"],
        timeout=cfg["timeout_seconds"], max_retries=0,
    )


def _clean(text: str | None) -> str:
    """Remove any <think>...</think> reasoning block some models put in content."""
    return _THINK_RE.sub("", text or "").strip()


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> ChatResult:
    """Send one chat request and return the reply and any tool calls."""
    cfg = load_config()["llm"]
    if cfg.get("disable_thinking"):
        # Prefill an empty think block, the same thing Qwen's chat template does
        # when thinking is off. Only added to the request, never to `messages`.
        messages = [*messages, _NO_THINK_PREFILL]
    kwargs: dict[str, Any] = {
        "model": model or cfg["model"],
        "messages": messages,
        "temperature": cfg["temperature"] if temperature is None else temperature,
    }
    if tools:
        kwargs["tools"] = tools

    resp = get_client().chat.completions.create(**kwargs)
    msg = resp.choices[0].message

    calls = []
    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"_raw": tc.function.arguments}
        calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))

    usage = resp.usage
    return ChatResult(
        content=_clean(msg.content),
        tool_calls=calls,
        raw_message=msg,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
    )


# --- Phase 1 test tool -------------------------------------------------------

def get_time() -> dict:
    """Return the current local date and time."""
    now = datetime.now()
    return {"iso": now.isoformat(timespec="seconds"), "weekday": now.strftime("%A")}


GET_TIME_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current local date and time. Use this whenever the user asks what time or date it is.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


if __name__ == "__main__":
    cfg = load_config()["llm"]
    print(f"Model: {cfg['model']} @ {cfg['base_url']}\n")

    r = chat([{"role": "user", "content": "عرّف نفسك في جملة واحدة."}])
    print("Plain reply:\n ", r.content, f"\n  (tokens: {r.prompt_tokens} in / {r.completion_tokens} out)\n")

    r = chat([{"role": "user", "content": "كم الساعة الآن؟"}], tools=[GET_TIME_SCHEMA])
    if r.tool_calls:
        for tc in r.tool_calls:
            print(f"Tool call: {tc.name}({tc.arguments})")
            print("  ->", get_time())
    else:
        print("No tool call. Reply:", r.content)

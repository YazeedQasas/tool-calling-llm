"""Local LLM client.

Talks to any OpenAI-compatible local server (LM Studio by default) using the
settings in config.yaml. No external API is ever called: base_url points at
localhost.

- chat(): one request, returns the reply and any tool calls.
- run_tool_loop(): model -> tool call -> run -> result back -> repeat, until
  the model answers or max_steps is reached. Every call is logged.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache
from typing import Any, Callable

from openai import OpenAI

from src.config import load_config

log = logging.getLogger("legal.tools")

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


# --- tool-call loop --------------------------------------------------------------

SYSTEM_PROMPT = """أنت مساعد قانوني تجريبي يعمل على بيانات وهمية (قضايا وقوانين تجريبية).
تاريخ اليوم: {today}.

القواعد:
1. استخدم الأدوات للحصول على أي معلومة عن القضايا أو القوانين. لا تجب من ذاكرتك.
2. لا تحسب التواريخ أو المدد أو المبالغ بنفسك أبداً؛ استدع أداة الحساب المناسبة.
3. اكتب الإجابة باللغة العربية، بإيجاز ووضوح، اعتماداً على نتائج الأدوات فقط.
4. وثّق كل معلومة بمعرّف مصدرها بين قوسين معقوفين كما ورد في نتائج الأدوات، مثل [CASE-3] أو [PROC-5].
   لا تذكر معرّفاً لم يرد في نتائج الأدوات.
5. إذا أعادت الأداة أن المعلومة غير موجودة، فقل ذلك بوضوح ولا تخمّن."""


EventFn = Callable[[dict], None]


def _noop(_: dict) -> None:
    pass


def tool_end_event(entry: "ToolCallLog") -> dict:
    """The progress event sent after a tool call finishes (result itself is left out)."""
    result = entry.result or {}
    return {"type": "tool_end", "name": entry.name, "duration_ms": entry.duration_ms, "error": entry.error,
            "found": result.get("found", True) if isinstance(result, dict) else True,
            "source_ids": list(result.get("source_ids", [])) if isinstance(result, dict) else []}


@dataclass
class ToolCallLog:
    name: str
    arguments: dict
    duration_ms: float
    result: Any = None
    error: str | None = None


@dataclass
class LoopResult:
    answer: str
    tool_calls: list[ToolCallLog] = field(default_factory=list)
    steps: int = 0                       # model requests made
    stopped: str = "answered"            # answered | max_steps
    prompt_tokens: int = 0               # summed over all requests
    completion_tokens: int = 0
    latency_ms: float = 0.0
    source_ids: list[str] = field(default_factory=list)  # every source id any tool returned


def system_prompt() -> str:
    return SYSTEM_PROMPT.format(today=date.today().isoformat())


def execute_tool(name: str, arguments: dict, allowed: list[str] | None) -> ToolCallLog:
    """Run one tool call. Errors become a result the model can read, never a crash."""
    from src.tools.registry import TOOLS

    start = time.perf_counter()
    log_entry = ToolCallLog(name=name, arguments=arguments, duration_ms=0.0)
    if name not in TOOLS or (allowed is not None and name not in allowed):
        log_entry.error = "unknown_tool"
        log_entry.result = {"found": False, "error": "unknown_tool",
                            "message": f"No tool named '{name}' is available. Available: {allowed or sorted(TOOLS)}."}
    elif "_raw" in arguments:
        log_entry.error = "bad_arguments"
        log_entry.result = {"found": False, "error": "bad_arguments",
                            "message": f"Arguments were not valid JSON: {arguments['_raw']!r}"}
    else:
        try:
            log_entry.result = TOOLS[name].fn(**arguments)
        except TypeError as e:  # missing or unexpected arguments
            log_entry.error = "bad_arguments"
            log_entry.result = {"found": False, "error": "bad_arguments", "message": str(e)}
        except Exception as e:  # a tool bug must not end the conversation
            log_entry.error = type(e).__name__
            log_entry.result = {"found": False, "error": "tool_failed", "message": str(e)}
    log_entry.duration_ms = round((time.perf_counter() - start) * 1000, 1)
    log.info("tool %s(%s) %.0fms%s", name, json.dumps(arguments, ensure_ascii=False),
             log_entry.duration_ms, f" ERROR {log_entry.error}" if log_entry.error else "")
    return log_entry


def run_tool_loop(
    question: str,
    tool_names: list[str] | None = None,
    max_steps: int | None = None,
    system: str | None = None,
    history: list[dict] | None = None,
    on_event: EventFn | None = None,
) -> LoopResult:
    """Answer `question` using the named tools (default: all registered tools).

    The model may call tools for up to `max_steps` rounds; after that it is
    asked to answer from what it has, with no tools offered.

    `on_event`, if given, receives progress events as they happen:
    llm_start / llm_end around each model call, tool_start / tool_end around
    each tool call.
    """
    from src.tools.registry import schemas

    max_steps = max_steps or load_config()["llm"]["max_steps"]
    tools = schemas(tool_names)
    messages = [{"role": "system", "content": system or system_prompt()}, *(history or []),
                {"role": "user", "content": question}]
    out = LoopResult(answer="")
    start = time.perf_counter()
    emit = on_event or _noop

    while True:
        final_round = out.steps >= max_steps
        emit({"type": "llm_start", "step": out.steps + 1, "tools_offered": not final_round and bool(tools)})
        r = chat(messages, tools=None if final_round else tools)
        out.steps += 1
        emit({"type": "llm_end", "step": out.steps, "tool_calls": 0 if final_round else len(r.tool_calls),
              "completion_tokens": r.completion_tokens or 0})
        out.prompt_tokens += r.prompt_tokens or 0
        out.completion_tokens += r.completion_tokens or 0
        if not r.tool_calls or final_round:
            out.answer = r.content
            out.stopped = "max_steps" if final_round else "answered"
            break

        messages.append({
            "role": "assistant", "content": r.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)}}
                           for tc in r.tool_calls],
        })
        for tc in r.tool_calls:
            emit({"type": "tool_start", "name": tc.name, "arguments": tc.arguments})
            entry = execute_tool(tc.name, tc.arguments, tool_names)
            emit(tool_end_event(entry))
            out.tool_calls.append(entry)
            for sid in (entry.result or {}).get("source_ids", []):
                if sid not in out.source_ids:
                    out.source_ids.append(sid)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(entry.result, ensure_ascii=False, default=str)})

    out.latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return out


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

"""Phase 1 checks: the local model answers and calls the get_time tool.

The model tests need the local LLM server running (see config.yaml); they are
skipped, not failed, when it is unreachable.
"""

import urllib.error
import urllib.request

import pytest

from src.config import load_config
from src.llm import GET_TIME_SCHEMA, chat, get_time


def _server_up() -> bool:
    cfg = load_config()["llm"]
    try:
        with urllib.request.urlopen(f"{cfg['base_url']}/models", timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


needs_llm = pytest.mark.skipif(not _server_up(), reason="local LLM server not reachable")


def test_get_time_shape():
    t = get_time()
    assert set(t) == {"iso", "weekday"}
    assert "T" in t["iso"]


@needs_llm
def test_model_replies():
    r = chat([{"role": "user", "content": "Reply with the single word: ready"}])
    assert r.content.strip()


@needs_llm
def test_model_calls_get_time():
    r = chat(
        [{"role": "user", "content": "كم الساعة الآن؟"}],
        tools=[GET_TIME_SCHEMA],
        temperature=0,
    )
    assert [tc.name for tc in r.tool_calls] == ["get_time"]

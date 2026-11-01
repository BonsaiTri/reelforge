"""Regression tests: thread-safe lazy provider discovery (engine/llm.py) and
the chapter-reduce prompt template (engine/outline.py).

Field failures (work/longform_fix/dryrun.log, job-012, 2026-11-01):

1. ``outline.plan()`` calls the LLM from 3 threads at once.  The first
   thread's lazy discovery set ``_discovered = True`` BEFORE the providers
   list was populated, so racing threads called ``available()`` with
   ``providers == []``, probed zero endpoints and cached ``_alive = []``.
   Every subsequent ``chat()`` then raised ``no LLM reachable`` and all
   blocks degraded to no-op keep-whole plans.
2. ``_REDUCE_SYSTEM`` contained unescaped JSON braces, so
   ``_REDUCE_SYSTEM.format(n=...)`` raised ``KeyError: 'chapters'`` on every
   call and the chapter-reduce LLM call never ran (chapters silently fell
   back to section gists).
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from reelforge import format as format_mod
from reelforge.engine import llm as llm_mod
from reelforge.engine import outline
from reelforge.engine.llm import LLM, Provider


class _FakeLLMHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible server: GET /v1/models, POST /v1/chat/completions."""

    def _send(self, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._send({"data": [{"id": "fake-model", "object": "model"}]})

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        self._send(
            {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "model": "fake-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "{}",
                            "reasoning_content": None,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            }
        )

    def log_message(self, *args) -> None:  # keep test output clean
        pass


@pytest.fixture()
def fake_provider():
    server = HTTPServer(("127.0.0.1", 0), _FakeLLMHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield Provider("fake", f"http://127.0.0.1:{server.server_address[1]}/v1", model="fake-model")
    server.shutdown()
    thread.join()


def test_concurrent_first_availability_does_not_poison(fake_provider, tmp_path, monkeypatch):
    """A thread arriving while a slow discovery is running must block until the
    provider list is populated — not race ahead with an empty list and cache
    an empty liveness result (the job-012 'no LLM reachable' field failure)."""
    in_discovery = threading.Event()

    def slow_discover(work_dir, **kw):
        in_discovery.set()  # the first caller is now inside discovery
        time.sleep(0.15)  # simulate a slow probe round
        return [fake_provider]

    monkeypatch.setattr(llm_mod, "discover_providers", slow_discover)

    llm = LLM(work_dir=tmp_path)
    results: list[list[str]] = []
    results_lock = threading.Lock()

    def worker() -> None:
        avail = llm.available()
        with results_lock:
            results.append([p.name for p in avail])

    first = threading.Thread(target=worker)
    first.start()
    assert in_discovery.wait(5), "first worker never reached discovery"
    # These arrive mid-discovery: they must see the populated list, not [].
    threads = [first] + [threading.Thread(target=worker) for _ in range(4)]
    for t in threads[1:]:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not any(t.is_alive() for t in threads), "a worker timed out"
    assert all(r == ["fake"] for r in results), f"concurrent availability got {results}"
    # The liveness cache must still be good once the race has settled.
    assert [p.name for p in llm.available()] == ["fake"]


def test_empty_provider_list_does_not_poison_liveness(fake_provider, tmp_path):
    """available() with no providers must not cache an empty liveness list;
    when providers appear later, liveness must be re-evaluated."""
    llm = LLM(providers=[], work_dir=tmp_path)
    assert llm.available() == []

    llm.providers.append(fake_provider)
    assert [p.name for p in llm.available()] == ["fake"]


def test_reduce_prompt_formats_cleanly():
    """Regression: unescaped JSON braces used to make .format() raise
    KeyError: 'chapters' before the LLM call ever happened."""
    text = outline._REDUCE_SYSTEM.format(n=3)
    assert '{"chapters": [{"title": "short chapter title, 2-6 words", "first_section": 0}]}' in text
    assert "one chapter per 3 sections" in text


def test_plan_chapters_uses_llm_and_prompt():
    """plan_chapters must reach the LLM with a well-formed system prompt
    (it used to raise KeyError in .format() and silently fall back)."""
    plans = [
        outline.BlockPlan(index=0, start=0.0, end=100.0, gist="opening"),
        outline.BlockPlan(index=1, start=100.0, end=200.0, gist="middle"),
        outline.BlockPlan(index=2, start=200.0, end=300.0, gist="closing"),
    ]
    seen: list[dict] = []

    class StubLLM:
        def json(self, messages, validate=None, attempts=1):
            seen.append(messages[0])
            obj = {"chapters": [{"title": "Synthetic chapter", "first_section": 0}]}
            return validate(obj) if validate else obj

    chapters = outline.plan_chapters(StubLLM(), plans, format_mod.get("longform"))
    assert seen, "plan_chapters never reached the LLM"
    assert '{"chapters": [{"title"' in seen[0]["content"]
    assert [c.title for c in chapters] == ["Synthetic chapter"]
    assert [c.source_start for c in chapters] == [0.0]

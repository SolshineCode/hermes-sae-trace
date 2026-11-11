"""Tests for scripts/stream_adapter.py using a fake non-streaming upstream."""
from __future__ import annotations

import importlib.util
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "stream_adapter", Path(__file__).resolve().parents[1] / "scripts" / "stream_adapter.py"
)
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)

REPLY = {
    "id": "chatcmpl-x", "object": "chat.completion", "created": 1, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hello there"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


class _Upstream(BaseHTTPRequestHandler):
    seen = []
    fail = False

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Upstream.seen.append(body)
        out = json.dumps({"error": {"message": "boom"}} if _Upstream.fail else REPLY).encode()
        self.send_response(500 if _Upstream.fail else 200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        out = b'{"object": "list", "data": []}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture()
def stack():
    up = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    adapter.Adapter.upstream = f"http://127.0.0.1:{up.server_address[1]}"
    ad = ThreadingHTTPServer(("127.0.0.1", 0), adapter.Adapter)
    threading.Thread(target=ad.serve_forever, daemon=True).start()
    _Upstream.seen.clear()
    _Upstream.fail = False
    yield f"http://127.0.0.1:{ad.server_address[1]}"
    up.shutdown()
    ad.shutdown()


def _post(base, payload):
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    return urllib.request.urlopen(req, timeout=10)


def test_non_streaming_request_passes_through(stack):
    body = json.loads(_post(stack, {"messages": []}).read())
    assert body["choices"][0]["message"]["content"] == "hello there"


def test_streaming_request_is_forwarded_as_non_streaming_and_replayed_as_sse(stack):
    resp = _post(stack, {"messages": [], "stream": True, "stream_options": {"include_usage": True}})
    assert resp.headers["Content-Type"] == "text/event-stream"
    text = resp.read().decode()
    assert "stream" not in _Upstream.seen[0]
    assert "stream_options" not in _Upstream.seen[0]
    events = [e[6:] for e in text.split("\n\n") if e.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    streamed = "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]
    )
    assert streamed == "hello there"
    assert any(c["choices"] and c["choices"][0]["finish_reason"] == "stop" for c in chunks)
    assert chunks[-1]["usage"]["total_tokens"] == 5


def test_upstream_error_is_surfaced_in_the_stream(stack):
    _Upstream.fail = True
    text = _post(stack, {"messages": [], "stream": True}).read().decode()
    assert "boom" in text
    assert text.rstrip().endswith("data: [DONE]")


def test_get_passes_through(stack):
    body = json.loads(urllib.request.urlopen(stack + "/v1/models", timeout=10).read())
    assert body["object"] == "list"

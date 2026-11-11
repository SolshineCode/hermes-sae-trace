#!/usr/bin/env python3
"""Streaming adapter for non-streaming OpenAI-compatible servers.

Hermes Agent calls a custom provider with ``stream: true``. A server that only
returns one JSON body (the reference SAE server does) leaves Hermes with an
empty stream, and Hermes retries the same request. This adapter sits in front
of such a server, forwards the request upstream as non-streaming, and replays
the reply as server-sent events. Non-streaming requests pass through untouched.

Only the Python standard library is used. It forwards to one upstream URL you
give it and talks to nothing else.

    python3 scripts/stream_adapter.py --upstream http://127.0.0.1:8077 --port 8078

then point Hermes at http://127.0.0.1:8078/v1.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEEPALIVE_SECONDS = 5.0
FORWARD_HEADERS = ("Content-Type", "Authorization", "X-Request-Id", "X-Hermes-Session-Id")


def _chunk(base: dict, delta: dict, finish_reason=None, usage=None) -> bytes:
    obj = dict(base)
    obj["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    if usage is not None:
        obj["usage"] = usage
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def completion_to_sse(reply: dict, include_usage: bool = False):
    """Yield SSE byte chunks that replay a chat.completion reply as a stream."""
    choice = (reply.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    base = {
        "id": reply.get("id", "chatcmpl-adapter"),
        "object": "chat.completion.chunk",
        "created": reply.get("created", int(time.time())),
        "model": reply.get("model", ""),
    }
    yield _chunk(base, {"role": "assistant", "content": ""})
    content = message.get("content")
    if content:
        yield _chunk(base, {"content": content})
    tool_calls = message.get("tool_calls")
    if tool_calls:
        indexed = []
        for i, call in enumerate(tool_calls):
            call = dict(call)
            call.setdefault("index", i)
            indexed.append(call)
        yield _chunk(base, {"tool_calls": indexed})
    yield _chunk(base, {}, finish_reason=choice.get("finish_reason") or "stop")
    if include_usage and reply.get("usage"):
        tail = dict(base)
        tail["choices"] = []
        tail["usage"] = reply["usage"]
        yield b"data: " + json.dumps(tail).encode() + b"\n\n"
    yield b"data: [DONE]\n\n"


class Adapter(BaseHTTPRequestHandler):
    upstream = "http://127.0.0.1:8077"
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _forward(self, method: str, body: bytes | None):
        headers = {h: self.headers[h] for h in FORWARD_HEADERS if self.headers.get(h)}
        req = urllib.request.Request(self.upstream + self.path, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=3600) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def _send(self, status: int, body: bytes):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            status, body = self._forward("GET", None)
        except Exception as exc:
            status, body = 502, json.dumps({"error": {"message": f"upstream unreachable: {exc}"}}).encode()
        self._send(status, body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        try:
            req = json.loads(raw or b"{}")
        except ValueError:
            return self._send(400, b'{"error": {"message": "invalid JSON body"}}')
        wants_stream = bool(req.get("stream"))
        include_usage = bool((req.get("stream_options") or {}).get("include_usage"))
        if wants_stream:
            req.pop("stream", None)
            req.pop("stream_options", None)
            raw = json.dumps(req).encode()
        result: dict = {}

        def call_upstream():
            try:
                result["status"], result["body"] = self._forward("POST", raw)
            except Exception as exc:
                result["status"] = 502
                result["body"] = json.dumps({"error": {"message": f"upstream unreachable: {exc}"}}).encode()

        if not wants_stream:
            call_upstream()
            return self._send(result["status"], result["body"])

        worker = threading.Thread(target=call_upstream, daemon=True)
        worker.start()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def write(data: bytes):
            self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
            self.wfile.flush()

        try:
            while worker.is_alive():
                worker.join(KEEPALIVE_SECONDS)
                if worker.is_alive():
                    write(b": keep-alive\n\n")
            if result.get("status") == 200:
                for piece in completion_to_sse(json.loads(result["body"]), include_usage):
                    write(piece)
            else:
                write(b"data: " + result.get("body", b"{}") + b"\n\n")
                write(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--upstream", default="http://127.0.0.1:8077")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8078)
    args = ap.parse_args()
    Adapter.upstream = args.upstream.rstrip("/")
    server = ThreadingHTTPServer((args.host, args.port), Adapter)
    print(f"[stream-adapter] {args.host}:{args.port} -> {Adapter.upstream}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""OpenAI-compatible HTTP front-end for the resident agent `--serve` worker.

    agent/agent model.q4 --serve 8081 ...              # resident model worker (localhost)
    agent/openai_server.py --port 8080 --worker 8081   # this shim, LAN-facing

Exposes POST /v1/chat/completions (stream + non-stream) and GET /v1/models.
Renders OpenAI `messages` into the Qwen4 chat template, forwards to the worker
over a local socket, and relays tokens back (SSE for stream=true). Requests are
serialized with a lock because the worker holds a single KV cache.

Stdlib only: no pip installs.
"""
import argparse, json, socket, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WORKER_HOST = "127.0.0.1"
WORKER_PORT = 8081
MODEL_NAME  = "qwen4-35b-a3b"
_lock = threading.Lock()   # one generation at a time (single KV cache in the worker)


def render_prompt(messages, no_think=True, effort="high"):
    """OpenAI messages -> Qwen4 chat template string."""
    sys_msgs  = [m["content"] for m in messages if m.get("role") == "system"]
    convo     = [m for m in messages if m.get("role") in ("user", "assistant")]
    parts = [f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"]
    sys_txt = "\n\n".join(sys_msgs) if sys_msgs else "You are a helpful assistant."
    parts.append(f"<|im_start|>system\n{sys_txt}<|im_end|>\n")
    for m in convo:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    # open the assistant turn; Qwen4 always opens <think>
    parts.append("<|im_start|>assistant\n" + ("<think></think>" if no_think else "<think>"))
    return "".join(parts)


def worker_stream(prompt, max_tokens, temperature):
    """Connect to the worker, send the request, yield token-text chunks.
    Returns the finish reason via the final (None, reason) tuple."""
    s = socket.create_connection((WORKER_HOST, WORKER_PORT), timeout=600)
    header = f"{max_tokens} {temperature}\n".encode()
    s.sendall(header + prompt.encode() + b"\x00")
    buf = b""
    reason = "stop"
    try:
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
            if b"\x00" in buf:
                body, rest = buf.split(b"\x00", 1)
                if body:
                    yield body.decode("utf-8", "replace")
                reason = rest.decode("utf-8", "replace").strip() or "stop"
                buf = b""
                break
            # keep a small tail in case a multibyte char is split across recvs
            safe = buf[:-3] if len(buf) > 3 else b""
            if safe:
                yield safe.decode("utf-8", "replace")
                buf = buf[len(safe):]
    finally:
        s.close()
    yield (None, reason)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # timestamped access line -> stdout (api.log)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"{ts} {self.address_string()} {fmt % args}", flush=True)

    def _access(self, model, stream, nchars, dur, finish, nmsg):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        rate = nchars / dur if dur > 0 else 0.0
        print(f"{ts} {self.address_string()} chat model={model} stream={stream} "
              f"msgs={nmsg} out_chars={nchars} {dur:.1f}s ~{rate:.0f} ch/s finish={finish}",
              flush=True)

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.end_headers()

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": MODEL_NAME, "object": "model", "owned_by": "local"}]})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._json(404, {"error": {"message": "not found"}})
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            return self._json(400, {"error": {"message": f"bad request: {e}"}})

        messages    = req.get("messages", [])
        max_tokens  = int(req.get("max_tokens") or 1024)
        temperature = float(req.get("temperature", 0.7))
        stream      = bool(req.get("stream", False))
        no_think    = not bool(req.get("reasoning", False))  # default: hide <think>
        prompt      = render_prompt(messages, no_think=no_think)
        cid         = "chatcmpl-" + uuid.uuid4().hex[:24]
        created     = int(time.time())
        t0          = time.time()
        n_out       = 0

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def sse(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()

            def frame(delta, finish=None):
                return {"id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": MODEL_NAME,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            sse(frame({"role": "assistant"}))
            finish = "stop"
            try:
                with _lock:
                    for item in worker_stream(prompt, max_tokens, temperature):
                        if isinstance(item, tuple):   # (None, reason) sentinel
                            finish = item[1]
                            break
                        n_out += len(item)
                        sse(frame({"content": item}))
            except Exception as e:
                sse(frame({"content": f"\n[server error: {e}]"}))
            sse(frame({}, finish=finish))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self._access(MODEL_NAME, True, n_out, time.time() - t0, finish, len(messages))
        else:
            text, finish = [], "stop"
            try:
                with _lock:
                    for item in worker_stream(prompt, max_tokens, temperature):
                        if isinstance(item, tuple):
                            finish = item[1]
                            break
                        text.append(item)
            except Exception as e:
                return self._json(502, {"error": {"message": f"worker error: {e}"}})
            content = "".join(text)
            n_out = len(content)
            self._access(MODEL_NAME, False, n_out, time.time() - t0, finish, len(messages))
            self._json(200, {
                "id": cid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                "choices": [{"index": 0, "finish_reason": finish,
                             "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080, help="OpenAI API port (LAN-facing)")
    ap.add_argument("--worker", type=int, default=8081, help="qwen --serve worker port")
    ap.add_argument("--host", default="0.0.0.0", help="bind address for the API")
    ap.add_argument("--model", default=MODEL_NAME)
    args = ap.parse_args()
    WORKER_PORT = args.worker
    MODEL_NAME = args.model
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"OpenAI API on http://{args.host}:{args.port}/v1  ->  worker 127.0.0.1:{args.worker}")
    srv.serve_forever()

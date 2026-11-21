"""Local HTTP and streaming chat interface for QIN's persistent native runtime.

The server owns one runtime for its lifetime. Requests share its weight memory,
while the runtime creates independent sequence state for each generation.
"""
from __future__ import annotations

import argparse
import json
import math
import select
import socket
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

MODEL_ID = "huihui_ai/Qwen3.8-abliterated:27b"
MAX_REQUEST_BYTES = 65_536
MAX_PROMPT_CHARS = 32_768
MAX_MESSAGES = 64
MAX_NEW_TOKENS = 256


class RequestError(ValueError):
    pass


def validate_generation(payload, chat):
    """Validate the supported API subset before starting expensive inference."""
    if not isinstance(payload, dict):
        raise RequestError("The request must be a JSON object.")
    if payload.get("model", MODEL_ID) not in (MODEL_ID, "qin"):
        raise RequestError("This server runs " + MODEL_ID + ".")
    stream = payload.get("stream", False)
    if type(stream) is not bool:
        raise RequestError("stream must be true or false.")
    count = payload.get("max_completion_tokens", payload.get("max_tokens", 64))
    if type(count) is not int or not 1 <= count <= MAX_NEW_TOKENS:
        raise RequestError(f"max_tokens must be between 1 and {MAX_NEW_TOKENS}.")
    temperature = payload.get("temperature", 0.0)
    if (type(temperature) not in (int, float) or not math.isfinite(temperature)
            or not 0 <= temperature <= 2):
        raise RequestError("temperature must be between 0 and 2.")
    if type(payload.get("n", 1)) is not int or payload.get("n", 1) != 1:
        raise RequestError("Only one completion per request is supported.")
    for key, default in (("top_p", 1), ("presence_penalty", 0),
                         ("frequency_penalty", 0)):
        if payload.get(key, default) != default:
            raise RequestError(key + " is not supported by this native runtime.")
    if payload.get("seed") is not None:
        raise RequestError("seed is not supported by this native runtime.")
    for key in ("stop", "tools", "tool_choice", "logprobs", "logit_bias"):
        if payload.get(key) not in (None, False, [], {}):
            raise RequestError(key + " is not supported by this native runtime.")
    args = {"max_new_tokens": count, "temperature": float(temperature)}
    if chat:
        messages = payload.get("messages")
        if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
            raise RequestError(f"messages must contain 1 to {MAX_MESSAGES} entries.")
        checked = []
        total = 0
        for item in messages:
            if not isinstance(item, dict) or item.get("role") not in (
                    "system", "user", "assistant"):
                raise RequestError("Each message needs a system, user, or assistant role.")
            content = item.get("content")
            if not isinstance(content, str):
                raise RequestError("Only text message content is supported.")
            total += len(content)
            checked.append({"role": item["role"], "content": content})
        if total < 1 or total > MAX_PROMPT_CHARS:
            raise RequestError("Conversation text exceeds the request limit or is empty.")
        args["messages"] = checked
    else:
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not 1 <= len(prompt) <= MAX_PROMPT_CHARS:
            raise RequestError("prompt must be nonempty text within the request limit.")
        args["prompt"] = prompt
    return args, stream


class QINHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, runtime):
        if address[0] != "127.0.0.1":
            raise ValueError("QIN's local server binds to 127.0.0.1.")
        self.runtime = runtime
        self.generation_lock = threading.Lock()
        self.current_cancel = None
        self.last_generation = None
        self.started_at = time.time()
        super().__init__(address, QINRequestHandler)

    def status(self):
        result = dict(self.runtime.status())
        result["server"] = {
            "host": self.server_address[0], "port": self.server_address[1],
            "busy": self.generation_lock.locked(),
            "uptime_seconds": round(time.time() - self.started_at, 1),
        }
        result["last_generation"] = self.last_generation
        return result

    def server_close(self):
        if self.current_cancel is not None:
            self.current_cancel.set()
        super().server_close()


class QINRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "QIN/0.7"
    sys_version = ""

    def log_message(self, format, *args):
        # Do not put user prompt text or request bodies in console logs.
        return

    def _headers(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Connection", "close")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()
        self.close_connection = True

    def _json(self, status, value):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._headers(status, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def _error(self, status, message, kind="invalid_request_error"):
        self._json(status, {"error": {"message": message, "type": kind,
                                     "code": status}})

    def _local_request(self):
        host = self.headers.get("Host", "")
        accepted = {f"127.0.0.1:{self.server.server_port}",
                    f"localhost:{self.server.server_port}"}
        if host not in accepted:
            self._error(403, "Use this server's local address.")
            return False
        origin = self.headers.get("Origin")
        if origin is not None:
            parsed = urlsplit(origin)
            try:
                allowed = (parsed.scheme == "http" and parsed.hostname in
                           ("localhost", "127.0.0.1") and
                           parsed.port == self.server.server_port)
            except ValueError:
                allowed = False
            if not allowed:
                self._error(403, "Cross-origin requests are not enabled.")
                return False
        return True

    def do_GET(self):
        if not self._local_request():
            return
        path = urlsplit(self.path).path
        try:
            if path in ("/", "/index.html"):
                data = Path(__file__).with_name("webui.html").read_bytes()
                self._headers(200, "text/html; charset=utf-8", len(data))
                self.wfile.write(data)
            elif path == "/health":
                self._json(200, {"ok": True, "engine": "qin_native",
                                 "busy": self.server.generation_lock.locked()})
            elif path == "/api/status":
                self._json(200, self.server.status())
            elif path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": MODEL_ID,
                    "object": "model", "created": 0, "owned_by": "local"}]})
            elif path == "/favicon.ico":
                self._headers(204, "image/x-icon", 0)
            else:
                self._error(404, "Endpoint not found.")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _payload(self):
        if self.headers.get("Transfer-Encoding"):
            raise RequestError("Send a JSON body with Content-Length.")
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
            raise RequestError("Content-Type must be application/json.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise RequestError("Invalid Content-Length.") from exc
        if not 1 <= length <= MAX_REQUEST_BYTES:
            raise RequestError("Request body is empty or exceeds 64 KiB.")
        self.connection.settimeout(15)
        try:
            raw = self.rfile.read(length)
        finally:
            self.connection.settimeout(None)
        if len(raw) != length:
            raise RequestError("Incomplete request body.")
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise RequestError("Request body must be valid UTF-8 JSON.") from exc

    def do_POST(self):
        if not self._local_request():
            return
        path = urlsplit(self.path).path
        if path == "/api/cancel":
            if self.server.current_cancel is not None:
                self.server.current_cancel.set()
            self._json(200, {"cancel_requested": self.server.current_cancel is not None})
            return
        if path not in ("/v1/chat/completions", "/v1/completions"):
            self._error(404, "Endpoint not found.")
            return
        chat = path == "/v1/chat/completions"
        try:
            args, streaming = validate_generation(self._payload(), chat)
        except (RequestError, TimeoutError, OSError) as exc:
            self._error(400, str(exc))
            return
        if not self.server.generation_lock.acquire(blocking=False):
            self._error(409, "QIN is answering another request. Wait or stop that response.",
                        "server_busy")
            return
        cancel = threading.Event()
        monitor_stop = threading.Event()
        self.server.current_cancel = cancel
        monitor = threading.Thread(target=self._watch_disconnect,
                                   args=(cancel, monitor_stop), daemon=True)
        monitor.start()
        iterator = None
        headers_sent = False
        try:
            args["cancel"] = cancel
            iterator = iter(self.server.runtime.stream(**args))
            identity = ("chatcmpl-" if chat else "cmpl-") + "qin-" + uuid.uuid4().hex
            created = int(time.time())
            if streaming:
                self._headers(200, "text/event-stream; charset=utf-8")
                headers_sent = True
                if chat:
                    self._event(self._chunk(identity, created, chat, role=True))
            collected = []
            final = None
            for event in iterator:
                if cancel.is_set():
                    break
                if event.get("type") == "token":
                    text = event.get("text", "")
                    if not isinstance(text, str):
                        raise RuntimeError("The runtime returned invalid text.")
                    collected.append(text)
                    if streaming and text:
                        self._event(self._chunk(identity, created, chat, text=text))
                elif event.get("type") == "done":
                    final = event
                    # Exhaust normally so the runtime releases its lock and
                    # preserves reusable sequence state after a successful turn.
            if cancel.is_set():
                return
            if final is None:
                raise RuntimeError("The native runtime ended without a completion result.")
            output = final.get("text", "".join(collected))
            usage = dict(final.get("usage") or {})
            usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
            reason = final.get("finish_reason", "stop")
            metrics = final.get("metrics") or {}
            self.server.last_generation = {"usage": usage, "finish_reason": reason,
                                           "metrics": metrics, "completed_at": time.time()}
            if streaming:
                self._event(self._chunk(identity, created, chat, finish=reason,
                                        usage=usage, metrics=metrics))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                choice = {"index": 0, "finish_reason": reason}
                choice["message" if chat else "text"] = (
                    {"role": "assistant", "content": output} if chat else output)
                self._json(200, {"id": identity,
                    "object": "chat.completion" if chat else "text_completion",
                    "created": created, "model": MODEL_ID, "choices": [choice],
                    "usage": usage, "qin_metrics": metrics})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancel.set()
        except Exception as exc:
            cancel.set()
            message = str(exc) or type(exc).__name__
            try:
                if headers_sent:
                    self._event({"error": {"message": message, "type": "runtime_error"}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self._error(500, message, "runtime_error")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
        finally:
            monitor_stop.set()
            try:
                if iterator is not None and hasattr(iterator, "close"):
                    iterator.close()
            finally:
                self.server.current_cancel = None
                self.server.generation_lock.release()

    def _watch_disconnect(self, cancel, stopped):
        # MSG_PEEK does not consume bytes or interfere with the HTTP parser.
        # A closed browser tab can cancel an in-progress native generation.
        while not stopped.wait(0.2):
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                if readable and self.connection.recv(1, socket.MSG_PEEK) == b"":
                    cancel.set()
                    return
            except (OSError, ValueError):
                cancel.set()
                return

    @staticmethod
    def _chunk(identity, created, chat, text="", role=False, finish=None,
               usage=None, metrics=None):
        choice = {"index": 0, "finish_reason": finish}
        if chat:
            delta = {"role": "assistant"} if role else {}
            if text:
                delta["content"] = text
            choice["delta"] = delta
        else:
            choice["text"] = text
        result = {"id": identity,
                  "object": "chat.completion.chunk" if chat else "text_completion",
                  "created": created, "model": MODEL_ID, "choices": [choice]}
        if usage is not None:
            result["usage"] = usage
        if metrics is not None:
            result["qin_metrics"] = metrics
        return result

    def _event(self, value):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.wfile.write(b"data: " + data + b"\n\n")
        self.wfile.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description="QIN local memory-inference server")
    parser.add_argument("--port", type=int, default=8261)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--host-budget-gib", type=float, default=24)
    parser.add_argument("--gpu-budget-gib", type=float, default=6)
    parser.add_argument("--pinned-host-gib", type=float, default=0,
                        help="Pinned subset of the host budget (GiB; default 0)")
    parser.add_argument("--host-transfer-mode", choices=("blocking", "staged_blocking", "staged_async", "pipelined_async"),
                        default="blocking", help="Packed host transfer policy (default blocking)")
    parser.add_argument("--kernel-variant", choices=("legacy", "streamlined"), default="legacy",
                        help="Optional packed CUDA kernel variant (default legacy)")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be from 1 to 65535")
    from .runtime import QINRuntime
    runtime = QINRuntime(checkpoint=args.checkpoint, device=args.device,
                         host_budget_gib=args.host_budget_gib,
                         gpu_budget_gib=args.gpu_budget_gib,
                         pinned_host_budget_gib=args.pinned_host_gib,
                         host_transfer_mode=args.host_transfer_mode,
                         kernel_variant=args.kernel_variant,
                         prefill_chunk_size=8 if args.device=="cuda" else 1)
    server = None
    try:
        server = QINHTTPServer(("127.0.0.1", args.port), runtime)
        url = f"http://127.0.0.1:{args.port}"
        print("QIN native memory inference: " + url, flush=True)
        if args.open_browser:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nStopping QIN.", flush=True)
    finally:
        if server is not None:
            server.server_close()
            # Cancellation is observed at the runtime's next safe boundary.
            # Wait for that boundary before releasing shared model memory.
            with server.generation_lock:
                runtime.close()
        else:
            runtime.close()


if __name__ == "__main__":
    main()

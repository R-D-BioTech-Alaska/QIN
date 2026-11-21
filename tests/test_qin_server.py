"""Exercise the local API with a deterministic runtime; no model or GPU needed."""
import http.client
import json
import threading
import time
import unittest
from contextlib import contextmanager

from qin.server import MODEL_ID, QINHTTPServer, RequestError, validate_generation


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.cancelled = threading.Event()
        self.weight_memory_stats = {"host_transfer_mode": "blocking",
                                    "kernel_variant_requested": "legacy",
                                    "kernel_variant_active": None}

    def status(self):
        return {"model": MODEL_ID, "memory": {"host_resident_bytes": 1024},
                "weight_memory": dict(self.weight_memory_stats)}

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        self.entered.set()
        if self.block:
            while not self.release.wait(0.01):
                if kwargs["cancel"].is_set():
                    self.cancelled.set()
                    return
        yield {"type": "token", "text": "Hello "}
        yield {"type": "token", "text": "世界"}
        yield {"type": "done", "text": "Hello 世界", "finish_reason": "stop",
               "usage": {"prompt_tokens": 3, "completion_tokens": 2},
               "metrics": {"decode_tokens_per_second": 4.0,
                           "weight_memory": dict(self.weight_memory_stats)}}


@contextmanager
def serving(runtime=None):
    runtime = runtime or FakeRuntime()
    server = QINHTTPServer(("127.0.0.1", 0), runtime)
    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    worker.start()
    try:
        yield server, runtime
    finally:
        runtime.release.set()
        server.shutdown()
        server.server_close()
        worker.join(1)


def request(server, path, payload=None, *, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    request_headers = dict(headers or {})
    body = None
    method = "GET" if payload is None else "POST"
    if payload is not None:
        body = json.dumps(payload).encode()
        request_headers["Content-Type"] = "application/json"
    connection.request(method, path, body=body, headers=request_headers)
    response = connection.getresponse()
    status, content_type = response.status, response.getheader("Content-Type")
    content = response.read()
    connection.close()
    return status, content_type, content


def chat(**extra):
    return {"messages": [{"role": "user", "content": "hello"}], **extra}


def test_request_bounds_reject_before_inference():
    invalid = [
        {}, {"messages": []}, chat(max_tokens=0), chat(max_tokens=True),
        chat(max_tokens=257), chat(temperature=float("nan")), chat(model="another-model"),
        chat(stream="true"), chat(tools=[{"name": "tool"}]), chat(top_p=0.5), chat(seed=0),
        {"messages": [{"role": "user", "content": [{"type": "image"}]}]},
    ]
    for payload in invalid:
        with unittest.TestCase().assertRaises(RequestError):
            validate_generation(payload, True)


def test_health_models_ui_and_status_use_persistent_runtime():
    with serving() as (server, runtime):
        status, _, raw = request(server, "/health")
        assert status == 200 and json.loads(raw)["engine"] == "qin_native"
        status, _, raw = request(server, "/v1/models")
        assert json.loads(raw)["data"][0]["id"] == MODEL_ID
        status, content_type, raw = request(server, "/")
        assert status == 200 and content_type.startswith("text/html")
        assert b"Message QIN" in raw and b"/v1/chat/completions" in raw
        status, _, raw = request(server, "/api/status")
        assert json.loads(raw)["memory"]["host_resident_bytes"] == 1024
        assert runtime.calls == []


def test_nonstreaming_chat_and_completion_preserve_unicode_and_usage():
    with serving() as (server, runtime):
        status, _, raw = request(server, "/v1/chat/completions", chat(max_tokens=17))
        result = json.loads(raw)
        assert status == 200
        assert result["choices"][0]["message"]["content"] == "Hello 世界"
        assert result["usage"]["total_tokens"] == 5
        assert runtime.calls[0]["max_new_tokens"] == 17
        status, _, raw = request(server, "/v1/completions", {"prompt": "abc"})
        result = json.loads(raw)
        assert result["choices"][0]["text"] == "Hello 世界"
        assert len(runtime.calls) == 2


def test_streaming_frames_have_role_text_finish_and_done():
    with serving() as (server, _):
        status, content_type, raw = request(server, "/v1/chat/completions", chat(stream=True))
        frames = [line[6:] for line in raw.decode().splitlines() if line.startswith("data: ")]
        assert status == 200 and content_type.startswith("text/event-stream")
        assert frames[-1] == "[DONE]"
        chunks = [json.loads(frame) for frame in frames[:-1]]
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        assert "".join(x["choices"][0]["delta"].get("content", "") for x in chunks) == "Hello 世界"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["qin_metrics"]["decode_tokens_per_second"] == 4.0


def test_status_and_completion_metrics_preserve_requested_and_active_execution_settings():
    runtime = FakeRuntime()
    runtime.weight_memory_stats = {"host_transfer_mode": "staged_async",
        "kernel_variant_requested": "streamlined", "kernel_variant_active": None,
        "kernel_backend": "torch_dequant_matvec", "backend_note": "synthetic fallback",
        "asynchronous_transfer_bytes": 0, "packed_staging_resident_bytes": 0}
    with serving(runtime) as (server, _):
        status, _, raw = request(server, "/api/status")
        assert status == 200
        assert json.loads(raw)["weight_memory"] == runtime.weight_memory_stats
        for streaming in (False, True):
            status, _, raw = request(server, "/v1/chat/completions", chat(stream=streaming))
            assert status == 200
            if streaming:
                frames = [line[6:] for line in raw.decode().splitlines() if line.startswith("data: ")]
                result = json.loads(frames[-2])
            else:
                result = json.loads(raw)
            assert result["qin_metrics"]["weight_memory"] == runtime.weight_memory_stats
    assert all("kernel_variant" not in call and "host_transfer_mode" not in call
               for call in runtime.calls)


def test_busy_request_is_rejected_and_cancellation_releases_runtime():
    runtime = FakeRuntime()
    runtime.block = True
    with serving(runtime) as (server, _):
        first = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        first.request("POST", "/v1/chat/completions", body=json.dumps(chat(stream=True)),
                      headers={"Content-Type": "application/json"})
        response = first.getresponse()
        assert response.status == 200 and runtime.entered.wait(1)
        status, _, raw = request(server, "/v1/chat/completions", chat())
        assert status == 409 and json.loads(raw)["error"]["type"] == "server_busy"
        status, _, _ = request(server, "/api/cancel", {})
        assert status == 200 and runtime.cancelled.wait(1)
        response.read()
        first.close()
        for _ in range(100):
            if not server.generation_lock.locked():
                break
            time.sleep(0.01)
        assert not server.generation_lock.locked()


def test_external_origin_and_unknown_routes_are_rejected():
    with serving() as (server, runtime):
        status, _, _ = request(server, "/v1/chat/completions", chat(),
                               headers={"Origin": "https://example.com"})
        assert status == 403 and not runtime.calls
        status, _, _ = request(server, "/missing")
        assert status == 404


def test_browser_disconnect_cancels_native_work():
    runtime = FakeRuntime()
    runtime.block = True
    with serving(runtime) as (server, _):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        connection.request("POST", "/v1/chat/completions", body=json.dumps(chat(stream=True)),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 200 and runtime.entered.wait(1)
        response.close()
        connection.close()
        assert runtime.cancelled.wait(2)


def test_runtime_failure_is_visible_and_does_not_hold_generation_lock():
    class FailingRuntime(FakeRuntime):
        def stream(self, **kwargs):
            yield {"type": "token", "text": "Partial"}
            raise RuntimeError("controlled test failure")

    with serving(FailingRuntime()) as (server, _):
        status, _, raw = request(server, "/v1/chat/completions", chat(stream=True))
        assert status == 200
        assert b"controlled test failure" in raw and b"data: [DONE]" in raw
        assert not server.generation_lock.locked()


def test_server_cannot_bind_a_public_interface():
    with unittest.TestCase().assertRaises(ValueError):
        QINHTTPServer(("0.0.0.0", 0), FakeRuntime())


def load_tests(loader, standard_tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(value)
                              for name, value in globals().items()
                              if name.startswith("test_") and callable(value))

"""CPU-reference guards with synthetic JSON and mocked I/O; no owner access."""
from copy import deepcopy
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/capture_cpu_reference_20261121.py"
SPEC = importlib.util.spec_from_file_location("qin_cpu_reference_tested", SCRIPT)
control = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(control)


def response(text="abcdeFgh"):
    rows = []
    for char in text:
        choices = list(dict.fromkeys([ord(char), ord("F"), ord("N"), *range(33, 127)]))[:20]
        alternatives = [dict(token=chr(v), bytes=[v], logprob=-.5-.1*i) for i, v in enumerate(choices)]
        rows.append(dict(token=char, bytes=[ord(char)], logprob=-.5, top_logprobs=alternatives))
    return dict(model=control.MODEL_ID, done=True, response=text, prompt_eval_count=1,
                prompt_eval_cached_count=0, eval_count=8, logprobs=rows)


def evidence():
    return dict(hashes={"synthetic_guard": "unchanged"}, source_audit={"synthetic": True},
        checkpoint_identity=dict(size_bytes=16810714400, mtime_ns=1793849725911920700, device=1, inode=2),
        request=dict(model=control.MODEL_ID, prompt=" المط", stream=False, raw=True, think=False,
            keep_alive=0, logprobs=True, top_logprobs=20, options=dict(num_predict=8, num_ctx=512,
                seed=20261121, draft_num_predict=0, temperature=0., top_k=1, top_p=1., min_p=0.,
                repeat_penalty=1., repeat_last_n=0, presence_penalty=0., frequency_penalty=0., stop=[])),
        mixed_response=response(), mixed_loaded_model=dict(context_length=2048),
        native_bytes=[bytes([x]) for x in b"abcdeNij"], native_sixth_margin=-.11)


class FakeAPI:
    def __init__(self, *, loaded_metadata=None, initially_loaded=False, generation_error=False,
                 unload_error=False, version=control.VERSION, text="abcdeFgh"):
        self.loaded = initially_loaded
        self.generation_error, self.unload_error = generation_error, unload_error
        self.version, self.text, self.calls = version, text, []
        self.metadata = loaded_metadata if loaded_metadata is not None else dict(
            name=control.MODEL_ID, model=control.MODEL_ID, digest=control.MODEL_DIGEST,
            size=17363139293, size_vram=0, context_length=2048, runner="llamacpp")
        self.last_metadata = dict(bytes=100, response_sha256="synthetic")

    def request(self, endpoint, payload=None, *, deadline, timeout):
        self.calls.append((endpoint, deepcopy(payload), deadline, timeout))
        if not 0 < timeout <= 240 or not deadline <= 295:
            raise AssertionError("unbounded fake request")
        if endpoint == "/api/version": return {"version": self.version}
        if endpoint == "/api/ps": return {"models": [deepcopy(self.metadata)] if self.loaded else []}
        if endpoint == "/api/tags": return {"models": [{"name": control.MODEL_ID, "digest": control.MODEL_DIGEST}]}
        if endpoint == "/api/show": return dict(details={"quantization_level": "Q4_K_M"},
            model_info={"general.architecture": "qwen35", "qwen35.embedding_length": 5120, "qwen35.block_count": 65},
            modelfile="FROM private-location/sha256-"+control.LANGUAGE_SHA256)
        if endpoint == "/api/generate" and payload.get("options"):
            self.loaded = True
            if self.generation_error: raise TimeoutError("synthetic generation timeout")
            return response(self.text)
        if endpoint == "/api/generate" and payload == {"model": control.MODEL_ID, "keep_alive": 0}:
            if self.unload_error: raise TimeoutError("synthetic unload timeout")
            self.loaded = False
            return dict(model=control.MODEL_ID, done=True, done_reason="unload")
        raise AssertionError("unexpected fake endpoint or payload")


class CPUReferenceTests(unittest.TestCase):
    def run_fake(self, api=None, *, listener=False, ram=None, bad_source=False, final_stat_changed=False):
        temporary = tempfile.TemporaryDirectory(prefix="qin_cpu_reference_fake_")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        data = evidence()
        api = api or FakeAPI()
        system = SimpleNamespace(CONN_LISTEN="LISTEN",
            net_connections=lambda **kw: [SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(port=8261))] if listener else [],
            virtual_memory=lambda: SimpleNamespace(available=ram if ram is not None else 64 << 30))
        def load(_):
            if bad_source: raise ValueError("pinned source changed")
            return data
        stat_calls = []
        def stat(_):
            result = dict(data["checkpoint_identity"])
            if final_stat_changed and stat_calls: result["mtime_ns"] += 1
            stat_calls.append(True)
            return result
        with redirect_stdout(io.StringIO()):
            code = control.run_capture("new.json", root=root, api=api, system=system, clock=lambda: 0.,
                evidence_loader=load, hash_reader=lambda _: data["hashes"], stat_reader=stat, sleep=lambda _: None)
        return code, json.loads((root/"benchmarks/results/new.json").read_text()), api

    def test_one_exact_cpu_request_and_owned_cleanup(self):
        code, receipt, api = self.run_fake()
        self.assertEqual(code, 0)
        expected = deepcopy(evidence()["request"])
        expected["options"]["num_gpu"] = 0
        expected["keep_alive"] = "20s"
        generated = [p for e, p, _, _ in api.calls if e == "/api/generate"]
        self.assertEqual(generated, [expected, {"model": control.MODEL_ID, "keep_alive": 0}])
        self.assertTrue(receipt["cpu_placement_verified"])
        self.assertTrue(receipt["selected_model_unloaded"])
        self.assertEqual(receipt["response"], response())
        self.assertTrue(receipt["comparison"]["sixth"]["margin_comparison_available"])
        self.assertNotIn("private-location", json.dumps(receipt))

    def test_placement_guard_rejects_missing_wrong_and_noninteger_zero(self):
        base = FakeAPI().metadata
        changes = [dict(size_vram=1), dict(size_vram=None), dict(size_vram=0.0),
                   dict(size_vram=False), dict(digest="unverified"), dict(size=0), dict(context_length=512)]
        for change in changes:
            with self.subTest(change=change):
                metadata = {**base, **change}
                code, receipt, api = self.run_fake(FakeAPI(loaded_metadata=metadata))
                self.assertEqual(code, 1)
                self.assertFalse(receipt["cpu_placement_verified"])
                self.assertIn("response", receipt)
                if "digest" in change:
                    self.assertFalse(any(p == {"model": control.MODEL_ID, "keep_alive": 0} for _, p, _, _ in api.calls))
                else:
                    self.assertTrue(receipt["selected_model_unloaded"])
        absent = control.selected_models({"models": []})
        with self.assertRaises(ValueError): control.observed_cpu_model(absent, 2048)
        missing = deepcopy(base); missing.pop("size_vram")
        with self.assertRaises(ValueError): control.observed_cpu_model(control.selected_models({"models": [missing]}), 2048)

    def test_preflight_refusals_never_generate_or_unload(self):
        for options in [dict(listener=True), dict(ram=1), dict(bad_source=True),
                        dict(api=FakeAPI(initially_loaded=True)), dict(api=FakeAPI(version="changed"))]:
            with self.subTest(options=tuple(options)):
                code, receipt, api = self.run_fake(**options)
                self.assertEqual(code, 1)
                self.assertTrue(receipt["reference_generation_not_started"])
                self.assertFalse(any(e == "/api/generate" for e, _, _, _ in api.calls))

    def test_generation_timeout_still_cleans_only_owned_model(self):
        code, receipt, api = self.run_fake(FakeAPI(generation_error=True))
        self.assertEqual(code, 1)
        self.assertEqual(receipt["failure"]["type"], "TimeoutError")
        self.assertTrue(receipt["selected_model_unloaded"])
        self.assertEqual([p for e, p, _, _ in api.calls if e == "/api/generate"][-1],
                         {"model": control.MODEL_ID, "keep_alive": 0})

    def test_transient_absence_after_timeout_or_incomplete_response_is_unverified(self):
        class Incomplete(FakeAPI):
            def __init__(self, timeout):
                super().__init__(); self.timeout = timeout
            def request(self, endpoint, payload=None, **kwargs):
                if endpoint == "/api/generate" and payload.get("options"):
                    self.calls.append((endpoint, deepcopy(payload), kwargs["deadline"], kwargs["timeout"]))
                    if self.timeout: raise TimeoutError("load still pending")
                    result = response(); result["done"] = False
                    return result
                return super().request(endpoint, payload, **kwargs)
        for timeout in (True, False):
            with self.subTest(timeout=timeout):
                code, receipt, api = self.run_fake(Incomplete(timeout))
                self.assertEqual(code, 1)
                self.assertTrue(receipt["cleanup_absence_observed"])
                self.assertFalse(receipt["generation_request_completed"])
                self.assertFalse(receipt["selected_model_unloaded"])
                self.assertFalse(receipt["owned_unload_acknowledged"])
                self.assertIn("point-in-time absence", receipt["cleanup_failure"]["message"])
                self.assertFalse(any(p == {"model": control.MODEL_ID, "keep_alive": 0} for _, p, _, _ in api.calls))

    def test_cleanup_failure_and_final_identity_change_are_visible(self):
        code, receipt, _ = self.run_fake(FakeAPI(unload_error=True))
        self.assertEqual(code, 1)
        self.assertFalse(receipt["selected_model_unloaded"])
        self.assertIn("cleanup_failure", receipt)
        code, receipt, _ = self.run_fake(final_stat_changed=True)
        self.assertEqual(code, 1)
        self.assertFalse(receipt["checkpoint_identity_unchanged"])

    def test_probabilities_are_never_compared_after_prefix_divergence(self):
        comparison = control.compare_response(response("abXdeFgh"), evidence())
        self.assertEqual(comparison["mixed_reference"]["first_divergent_position_1_based"], 3)
        self.assertEqual([x["position"] for x in comparison["mixed_reference"]["aligned_probability_comparisons"]], [1, 2, 3])
        self.assertFalse(comparison["sixth"]["prefix_aligned_to_both"])
        self.assertFalse(comparison["sixth"]["margin_comparison_available"])

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); target = root/"benchmarks/results/old.json"
            target.parent.mkdir(parents=True); target.write_text("preserved")
            api = FakeAPI()
            with self.assertRaises(FileExistsError): control.run_capture("old.json", root=root, api=api)
            self.assertEqual(target.read_text(), "preserved")
            self.assertEqual(api.calls, [])

    def test_transport_is_bounded_fixed_host_and_rejects_invalid_json(self):
        class Connection:
            def __init__(self, raw, status=200, declared=None):
                self.raw, self.status, self.declared = raw, status, declared
                self.sock = SimpleNamespace(settimeout=lambda value: None, shutdown=lambda how: None)
                self.closed = False
            def request(self, method, endpoint, **kw): self.sent = (method, endpoint)
            def getresponse(self):
                body = io.BytesIO(self.raw)
                return SimpleNamespace(status=self.status, getheader=lambda _: self.declared,
                                       read1=body.read, close=body.close)
            def close(self): self.closed = True
        for raw, status, declared in [(b'[]', 200, None), (b'{"n":NaN}', 200, None),
                                      (b'{"n":1e999}', 200, None), (b'{}', 302, None),
                                      (b'{}', 200, str(control.MAX_JSON_BYTES+1))]:
            with self.subTest(raw=raw, status=status):
                connection = Connection(raw, status, declared)
                def factory(host, port, timeout):
                    self.assertEqual((host, port), ("127.0.0.1", 11434))
                    return connection
                api = control.LoopbackAPI(connection_factory=factory)
                with self.assertRaises((ValueError, RuntimeError)):
                    api.request("/api/ps", deadline=time.monotonic()+2, timeout=1)
                self.assertTrue(connection.closed)
        with patch.object(control, "MAX_JSON_BYTES", 8):
            connection = Connection(b'123456789')
            api = control.LoopbackAPI(connection_factory=lambda *a, **k: connection)
            with self.assertRaises(ValueError): api.request("/api/ps", deadline=time.monotonic()+2, timeout=1)
        api = control.LoopbackAPI(connection_factory=lambda *a, **k: self.fail("must not connect"))
        with self.assertRaises(ValueError): api.request("https://outside.invalid", deadline=time.monotonic()+2, timeout=1)
        with self.assertRaises(TimeoutError): api.request("/api/ps", deadline=time.monotonic()-1, timeout=1)


if __name__ == "__main__":
    unittest.main()

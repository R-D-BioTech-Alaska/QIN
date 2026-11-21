"""Reference capture validation with fake HTTP/process metadata; no inference."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "capture_reference_placement.py"
SPEC = importlib.util.spec_from_file_location("qin_reference_capture_tested", SCRIPT)
capture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capture)


class CaptureSafetyTests(unittest.TestCase):
    def test_only_whitelisted_nonsensitive_flags_are_recorded(self):
        command = ["llama-server.exe", "--model", "private-model-path", "-ngl", "52",
                   "--cache-type-k=f16", "--cache-type-v", "f16", "-c", "512",
                   "--flash-attn", "auto", "--api-key", "DO_NOT_RECORD", "--threads", "DO_NOT_RECORD"]
        value = capture.safe_runner_flags(command)
        self.assertEqual(value["explicit_flags"], {"gpu_layers": "52", "key_cache_type": "f16",
                                                  "value_cache_type": "f16", "context_size": "512",
                                                  "flash_attention": "auto"})
        self.assertNotIn("DO_NOT_RECORD", json.dumps(value))
        self.assertNotIn("private-model-path", json.dumps(value))
        self.assertIsNone(value["actual_gpu_layer_count"])

    def test_process_list_does_not_persist_other_model_metadata(self):
        value = capture.selected_process_models({"models": [
            {"name": "unrelated-private-project", "size": 123},
            {"name": capture.MODEL_ID, "size": 10, "size_vram": 6, "unknown_private_field": "DROP"}]})
        self.assertEqual(value["other_loaded_model_count"], 1)
        self.assertEqual(value["selected_models"][0]["size_vram"], 6)
        self.assertNotIn("unrelated-private-project", json.dumps(value))
        self.assertNotIn("DROP", json.dumps(value))

    def test_runner_must_belong_to_ollama_and_selected_model(self):
        def process(pid, parent_name, model):
            return SimpleNamespace(info={"name": "llama-server.exe", "pid": pid}, pid=pid,
                exe=lambda: r"C:\Ollama\lib\llama-server.exe",
                parent=lambda: SimpleNamespace(name=lambda: parent_name, exe=lambda: "C:\\bin\\" + parent_name),
                cmdline=lambda: ["llama-server.exe", "--model", model, "-ngl", "auto", "--secret", "DROP"],
                create_time=lambda: 1000.0, is_running=lambda: True)
        model = r"I:\model\sha256-" + capture.MODEL_DIGEST
        processes = [process(1, "other-project.exe", model), process(2, "ollama.exe", "other-model"),
                     process(3, "ollama.exe", model)]
        fake = SimpleNamespace(process_iter=lambda attributes: processes)
        result = capture.runner_configuration([model], fake)
        self.assertEqual([x["pid"] for x in result["runners"]], [3])
        self.assertNotIn("DROP", json.dumps(result))
        self.assertNotIn(model, json.dumps(result))

    def run_fake(self, *, generation_error=False, preloaded=False, qin_running=False, unload_error=False):
        temp = tempfile.TemporaryDirectory(prefix="qin_reference_capture_test_")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        results = root / "benchmarks" / "results"
        results.mkdir(parents=True)
        response = {"model": capture.MODEL_ID, "done": True, "response": "reference",
                    "prompt_eval_count": 1, "eval_count": 8,
                    "logprobs": [{"token": str(i), "bytes": [48 + i], "top_logprobs": []} for i in range(8)]}
        baseline = {"status": "complete", "references": {"arabic": {
            "request": capture.expected_payload(), "response": response}}}
        raw = json.dumps(baseline).encode()
        old = results / "nonspec_reference_20261121.json"
        old.write_bytes(raw)
        calls = []
        def request(endpoint, payload=None, **kwargs):
            calls.append((endpoint, deepcopy(payload)))
            if endpoint == "/api/version": return {"version": capture.REFERENCE_VERSION}
            if payload.get("keep_alive") == 0:
                if unload_error: raise TimeoutError("unload timeout")
                return {"model": capture.MODEL_ID, "done": True, "done_reason": "unload"}
            if generation_error: raise TimeoutError("generation timeout")
            return deepcopy(response)
        fake_module = ModuleType("qin.qwen38_reference")
        fake_module._request_json = request
        fake_module.identify = lambda: (
            SimpleNamespace(model_id=capture.MODEL_ID, architecture="qwen35", quantization="Q4_K_M",
                            embedding_width=5120, total_blocks=65),
            {"gguf_blob_locations": ["sha256-" + capture.MODEL_DIGEST]})
        empty = {"models": []}
        loaded = {"models": [{"name": capture.MODEL_ID, "size": 100, "size_vram": 80}]}
        states = ([loaded] if preloaded else [empty, empty] if generation_error else [empty, loaded, empty])
        with ExitStack() as stack:
            stack.enter_context(patch.object(capture, "ROOT", root))
            stack.enter_context(patch.object(capture, "REFERENCE_RECEIPT_SHA256", hashlib.sha256(raw).hexdigest()))
            stack.enter_context(patch.object(capture, "qin_port_open", return_value=qin_running))
            stack.enter_context(patch.object(capture, "api_ps", side_effect=states))
            stack.enter_context(patch.object(capture, "runner_configuration", return_value={"status": "captured", "runners": []}))
            stack.enter_context(patch.dict("sys.modules", {"qin": ModuleType("qin"), "qin.qwen38_reference": fake_module}))
            stack.enter_context(redirect_stdout(io.StringIO()))
            code = capture.main(["--output", "new_reference.json"])
        self.assertEqual(old.read_bytes(), raw)
        return code, json.loads((results / "new_reference.json").read_text()), calls

    def test_one_exact_request_then_unload_and_old_receipt_preserved(self):
        code, receipt, calls = self.run_fake()
        self.assertEqual(code, 0)
        expected = capture.expected_payload()
        expected["keep_alive"] = "20s"
        self.assertEqual(calls[1], ("/api/generate", expected))
        self.assertEqual(calls[2], ("/api/generate", {"model": capture.MODEL_ID, "keep_alive": 0}))
        self.assertTrue(receipt["selected_model_unloaded"])
        self.assertTrue(receipt["comparison"]["all_token_bytes_match_saved_reference"])

    def test_generation_failure_still_unloads_in_finally(self):
        code, receipt, calls = self.run_fake(generation_error=True)
        self.assertEqual(code, 1)
        self.assertEqual(calls[-1][1], {"model": capture.MODEL_ID, "keep_alive": 0})
        self.assertTrue(receipt["selected_model_unloaded"])

    def test_existing_ollama_session_is_not_unloaded(self):
        code, receipt, calls = self.run_fake(preloaded=True)
        self.assertEqual(code, 1)
        self.assertEqual([endpoint for endpoint, _ in calls], ["/api/version"])
        self.assertTrue(receipt["reference_generation_not_started"])

    def test_existing_qin_listener_prevents_reference_calls(self):
        code, receipt, calls = self.run_fake(qin_running=True)
        self.assertEqual(code, 1)
        self.assertEqual(calls, [])
        self.assertTrue(receipt["reference_generation_not_started"])

    def test_unload_failure_is_visible_and_not_reported_success(self):
        code, receipt, calls = self.run_fake(unload_error=True)
        self.assertEqual(code, 1)
        self.assertFalse(receipt["selected_model_unloaded"])
        self.assertEqual(receipt["unload_error"], "TimeoutError")
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()

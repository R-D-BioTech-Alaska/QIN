"""Startup-option wiring with fake constructors; no GPU, HTTP or processes."""
from contextlib import ExitStack
import importlib.util
import io
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from qin import cli, server


def module(name, **values):
    result = ModuleType(name)
    result.__dict__.update(values)
    return result


def runtime_class():
    # Load the actual constructor without importing any model/checkpoint files.
    source = Path(__file__).resolve().parents[1] / "qin" / "runtime.py"
    spec = importlib.util.spec_from_file_location("qin._runtime_budget_tested", source)
    tested = importlib.util.module_from_spec(spec)
    checkpoint = module("qin.qwen35_checkpoint", MODEL_ID=server.MODEL_ID)
    with patch.dict(sys.modules, {checkpoint.__name__: checkpoint}):
        spec.loader.exec_module(tested)
    return tested.QINRuntime


class RuntimeBudgetTests(unittest.TestCase):
    def setUp(self):
        self.runtime = runtime_class()
        self.decoder = Mock(checkpoint=Path("unused.gguf"))
        self.make_decoder = Mock(return_value=self.decoder)
        self.make_tokenizer = Mock(return_value=SimpleNamespace(stop_token_ids=[]))
        self.torch = module("torch", set_num_threads=Mock())
        self.context = ExitStack()
        self.addCleanup(self.context.close)
        self.context.enter_context(patch.dict(sys.modules, {
            "torch": self.torch,
            "qin.qwen35_text_decoder": module("qin.qwen35_text_decoder",
                                             Qwen35NativeTextDecoder=self.make_decoder),
            "qin.gguf_tokenizer": module("qin.gguf_tokenizer",
                                        Qwen35GGUFTokenizer=self.make_tokenizer),
        }))

    def test_default_remains_unpinned(self):
        engine = self.runtime(device="cpu", gpu_budget_gib=0)
        config = self.make_decoder.call_args.kwargs["memory_config"]
        self.assertEqual(config["pinned_host_budget_bytes"], 0)
        self.assertEqual(config["host_budget_bytes"], 24 << 30)
        self.assertEqual(config["gpu_budget_bytes"], 0)
        self.assertEqual(config["host_transfer_mode"], "blocking")
        self.assertEqual(config["kernel_variant"], "legacy")
        engine.close()
        self.decoder.close.assert_called_once()

    def test_pinned_budget_is_a_subset_without_enlarging_total_host_budget(self):
        engine = self.runtime(device="cpu", host_budget_gib=0.5,
                              pinned_host_budget_gib=0.25, gpu_budget_gib=0,
                              workspace_mib=16)
        config = self.make_decoder.call_args.kwargs["memory_config"]
        self.assertEqual(config, {"host_budget_bytes": 1 << 29,
                                  "pinned_host_budget_bytes": 1 << 28,
                                  "gpu_budget_bytes": 0,
                                  "workspace_bytes": 16 << 20,
                                  "host_transfer_mode": "blocking",
                                  "kernel_variant": "legacy"})
        engine.close()

    def test_equal_host_and_pinned_budgets_are_valid_including_zero(self):
        for budget in (0, 2):
            with self.subTest(budget=budget):
                engine = self.runtime(device="cpu", host_budget_gib=budget,
                                      pinned_host_budget_gib=budget, gpu_budget_gib=0)
                config = self.make_decoder.call_args.kwargs["memory_config"]
                self.assertEqual(config["pinned_host_budget_bytes"], budget << 30)
                engine.close()

    def test_invalid_pinned_budgets_fail_before_model_allocation(self):
        for budget in (True, -1, float("nan"), float("inf"), 2.01):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                self.runtime(device="cpu", host_budget_gib=2,
                             pinned_host_budget_gib=budget, gpu_budget_gib=0)
        self.make_decoder.assert_not_called()
        self.make_tokenizer.assert_not_called()
        self.torch.set_num_threads.assert_not_called()

    def test_execution_options_reach_the_existing_shared_provider_config(self):
        for transfer in ("blocking", "staged_blocking", "staged_async", "pipelined_async"):
            for variant in ("legacy", "streamlined"):
                with self.subTest(transfer=transfer, variant=variant):
                    engine = self.runtime(device="cpu", gpu_budget_gib=0,
                        host_transfer_mode=transfer, kernel_variant=variant)
                    config = self.make_decoder.call_args.kwargs["memory_config"]
                    self.assertEqual(config["host_transfer_mode"], transfer)
                    self.assertEqual(config["kernel_variant"], variant)
                    self.assertEqual(config["host_budget_bytes"], 24 << 30)
                    self.assertEqual(config["pinned_host_budget_bytes"], 0)
                    engine.close()

    def test_invalid_execution_options_fail_before_model_allocation(self):
        for option in ("host_transfer_mode", "kernel_variant"):
            for invalid in (None, False, 1, "", "unrecognized"):
                with self.subTest(option=option, invalid=invalid), self.assertRaises(ValueError):
                    self.runtime(device="cpu", **{option: invalid})
        self.make_decoder.assert_not_called()
        self.make_tokenizer.assert_not_called()
        self.torch.set_num_threads.assert_not_called()

    def test_status_preserves_requested_and_active_provider_metadata(self):
        metadata = {"host_transfer_mode": "staged_async",
                    "kernel_variant_requested": "streamlined", "kernel_variant_active": None,
                    "kernel_backend": "torch_dequant_matvec", "backend_note": "synthetic fallback"}
        self.decoder.weight_memory.stats.return_value = metadata
        engine = self.runtime(device="cpu", gpu_budget_gib=0,
            host_transfer_mode="staged_async", kernel_variant="streamlined")
        self.assertEqual(engine.status()["weight_memory"], metadata)
        engine.close()


class CommandBudgetTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.stream.return_value = iter(())
        self.make_runtime = Mock(return_value=self.engine)
        self.fake_server = Mock(generation_lock=threading.Lock())
        self.context = ExitStack()
        self.addCleanup(self.context.close)
        self.context.enter_context(patch.dict(sys.modules, {
            "qin.runtime": module("qin.runtime", QINRuntime=self.make_runtime)}))
        self.context.enter_context(patch.object(server, "QINHTTPServer",
                                               return_value=self.fake_server))
        self.context.enter_context(patch("sys.stdout", new=io.StringIO()))

    def test_generate_cli_forwards_default_and_explicit_pinned_budget(self):
        for extra, expected in (([], 0), (["--pinned-host-gib", "1.5"], 1.5)):
            with self.subTest(expected=expected):
                self.make_runtime.reset_mock()
                self.engine.reset_mock()
                cli.main(["generate", "--prompt", "test", "--host-gib", "2",
                          "--gpu-gib", "0", "--device", "cpu", *extra])
                self.make_runtime.assert_called_once_with(
                    device="cpu", host_budget_gib=2.0, gpu_budget_gib=0.0,
                    pinned_host_budget_gib=expected, prefill_chunk_size=1,
                    host_transfer_mode="blocking", kernel_variant="legacy")
                self.engine.close.assert_called_once()

    def test_server_cli_forwards_default_and_explicit_pinned_budget(self):
        for extra, expected in (([], 0), (["--pinned-host-gib", "1.5"], 1.5)):
            with self.subTest(expected=expected):
                self.make_runtime.reset_mock()
                self.engine.reset_mock()
                server.main(["--host-budget-gib", "2", "--gpu-budget-gib", "0",
                             "--device", "cpu", *extra])
                self.make_runtime.assert_called_once_with(
                    checkpoint=None, device="cpu", host_budget_gib=2.0,
                    gpu_budget_gib=0.0, pinned_host_budget_gib=expected, prefill_chunk_size=1,
                    host_transfer_mode="blocking", kernel_variant="legacy")
                self.engine.close.assert_called_once()

    def test_serve_cli_forwards_through_server_parser_to_runtime(self):
        for extra, expected in (([], 0), (["--pinned-host-gib", "1.5"], 1.5)):
            with self.subTest(expected=expected):
                self.make_runtime.reset_mock()
                self.engine.reset_mock()
                cli.main(["serve", "--host-gib", "2", "--gpu-gib", "0",
                          "--device", "cpu", *extra])
                self.make_runtime.assert_called_once_with(
                    checkpoint=None, device="cpu", host_budget_gib=2.0,
                    gpu_budget_gib=0.0, pinned_host_budget_gib=expected, prefill_chunk_size=1,
                    host_transfer_mode="blocking", kernel_variant="legacy")
                self.engine.close.assert_called_once()

    def test_explicit_execution_options_reach_runtime_from_every_entry_point(self):
        for entry in ("generate", "serve", "server"):
            for transfer in ("staged_blocking", "staged_async", "pipelined_async"):
                with self.subTest(entry=entry, transfer=transfer):
                    self.make_runtime.reset_mock()
                    self.engine.reset_mock()
                    args = ["--device", "cpu", "--host-transfer-mode", transfer,
                            "--kernel-variant", "streamlined"]
                    if entry == "server":
                        server.main(args)
                    else:
                        if entry == "generate":
                            args += ["--prompt", "test"]
                        cli.main([entry, *args])
                    self.make_runtime.assert_called_once()
                    call = self.make_runtime.call_args.kwargs
                    self.assertEqual(call["host_transfer_mode"], transfer)
                    self.assertEqual(call["kernel_variant"], "streamlined")
                    self.assertEqual(call["prefill_chunk_size"], 1)
                    self.engine.close.assert_called_once()

    def test_unknown_execution_options_are_rejected_by_entry_point_parsers(self):
        for entry in ("generate", "serve", "server"):
            for option in ("--host-transfer-mode", "--kernel-variant"):
                with self.subTest(entry=entry, option=option), patch("sys.stderr", new=io.StringIO()):
                    args = ["--device", "cpu", option, "unrecognized"]
                    with self.assertRaises(SystemExit) as caught:
                        if entry == "server":
                            server.main(args)
                        else:
                            if entry == "generate": args += ["--prompt", "test"]
                            cli.main([entry, *args])
                    self.assertEqual(caught.exception.code, 2)
        self.make_runtime.assert_not_called()


    def test_cuda_application_entry_points_enable_qualified_prompt_chunks(self):
        for entry in ("generate", "serve", "server"):
            with self.subTest(entry=entry):
                self.make_runtime.reset_mock()
                self.engine.reset_mock()
                if entry == "server":
                    server.main(["--device", "cuda"])
                else:
                    args = [entry, "--device", "cuda"]
                    if entry == "generate":
                        args += ["--prompt", "test"]
                    cli.main(args)
                self.make_runtime.assert_called_once()
                self.assertEqual(self.make_runtime.call_args.kwargs["device"], "cuda")
                self.assertEqual(self.make_runtime.call_args.kwargs["prefill_chunk_size"], 8)
                self.engine.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()

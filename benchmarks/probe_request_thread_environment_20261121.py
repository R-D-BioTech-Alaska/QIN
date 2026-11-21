"""Observe QIN request-thread CPU settings without creating a CUDA context."""
from __future__ import annotations
import argparse, hashlib, json, os, threading, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".json"):
        raise ValueError("output must be a new JSON basename")
    output = ROOT / "benchmarks/results" / args.output
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    def snapshot():
        return dict(thread_name=threading.current_thread().name,
                    native_thread_id=threading.get_native_id(),
                    intraop_threads=torch.get_num_threads(),
                    interop_threads=torch.get_num_interop_threads(),
                    inference_mode=torch.is_inference_mode_enabled(),
                    grad_enabled=torch.is_grad_enabled(),
                    cuda_initialized=torch.cuda.is_initialized())
    receipt = dict(schema="qin.request_thread_environment.v1",
        started_utc=datetime.now(timezone.utc).isoformat(),
        torch_version=str(torch.__version__), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_generation_requested=False, server_calls=False, source_writes=False,
        initial=snapshot(), observations=[], worker_errors=[])
    if receipt["initial"]["cuda_initialized"]:
        raise RuntimeError("unexpected CUDA initialization before CPU-only probe")
    torch.set_num_threads(4)
    receipt["configured_main"] = snapshot()
    def worker(label, configure):
        try:
            record = dict(label=label, before=snapshot())
            if configure:
                torch.set_num_threads(4)
            record["after_configuration"] = snapshot()
            with torch.inference_mode():
                record["inference_scope"] = snapshot()
                # Tiny synthetic CPU operation initializes normal thread-local
                # tensor dispatch without loading model or CUDA data.
                value = torch.arange(64, dtype=torch.float32).sum().item()
            record["cpu_control_sum"] = value
            record["after_cpu_control"] = snapshot()
            receipt["observations"].append(record)
        except BaseException as exc:
            receipt["worker_errors"].append(dict(label=label, type=type(exc).__name__, message=str(exc)))
    for label, configure in (("fresh_worker", False), ("configured_worker", True), ("fresh_worker_after", False)):
        thread = threading.Thread(target=worker, args=(label, configure), name=label)
        thread.start()
        thread.join(timeout=15)
        if thread.is_alive():
            raise TimeoutError("CPU-only worker did not finish")
    receipt["final_main"] = snapshot()
    all_observations = [receipt["initial"], receipt["configured_main"], receipt["final_main"]]
    all_observations += [record[key] for record in receipt["observations"]
                         for key in ("before", "after_configuration", "inference_scope", "after_cpu_control")]
    receipt["cuda_remained_uninitialized"] = all(not item["cuda_initialized"] for item in all_observations)
    receipt["passed"] = (not receipt["worker_errors"] and len(receipt["observations"]) == 3
                         and receipt["cuda_remained_uninitialized"]
                         and all(item["cpu_control_sum"] == 2016 for item in receipt["observations"]))
    receipt["elapsed_seconds"] = time.perf_counter() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if receipt["passed"] else 1

if __name__ == "__main__":
    raise SystemExit(main())

"""Bounded real-weight transfer probe; production QIN source stays unchanged.

Compare pageable and pinned retained host storage through the existing
WeightMemory projection/window implementation. The opt-in subclass changes
only the destination allocation of one ~50 MiB source-bound packed tensor.
This is a component timing, never a full-model throughput claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensor", default="blk.63.ffn_up.weight")
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--output", default="qin_pinned_transfer_probe_20261121.json")
    args = parser.parse_args()
    if not 3 <= args.cycles <= 12:
        raise ValueError("cycles must be 3..12")
    name = Path(args.output)
    if name.name != args.output or name.suffix != ".json":
        raise ValueError("output must be a JSON basename")
    destination = ROOT / "benchmarks" / "results" / name
    if destination.exists():
        raise FileExistsError("preserve existing receipt: " + str(destination))
    receipt = {"schema": "qin.pinned_transfer_probe.v1", "passed": False,
               "full_model_throughput_measured": False}
    memories = []
    try:
        import numpy as np
        import torch
        from qin.gguf_matrix import GGUFMatrixRows
        from qin.qwen35_checkpoint import STAGING_ROOT, EXPECTED_BLOB_DIGESTS
        from qin.weight_memory import WeightMemory

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this bounded transfer probe")
        checkpoint = STAGING_ROOT / ("sha256-" + EXPECTED_BLOB_DIGESTS[0])
        reader = GGUFMatrixRows(checkpoint, architecture="qwen35")
        info = reader.tensor_info(args.tensor)
        if not 1 <= info["tensor_bytes"] <= 128 << 20:
            raise ValueError("probe tensor must be at most128 MiB")
        if info["ggml_type"] not in (12, 14):
            raise ValueError("select a real Q4_K/Q6_K projection")
        stat = checkpoint.stat()
        identity = (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
        receipt.update({
            "tensor": info, "checkpoint_size_bytes": stat.st_size,
            "checkpoint_mtime_ns": stat.st_mtime_ns,
            "checkpoint_sha256_from_verified_staging_name": EXPECTED_BLOB_DIGESTS[0],
            "checkpoint_full_sha256_recomputed": False,
            "weight_memory_source_sha256": hashlib.sha256(
                (ROOT / "qin" / "weight_memory.py").read_bytes()).hexdigest(),
            "probe_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        })

        class ProbeMemory(WeightMemory):
            def __init__(self, *, pinned):
                self.probe_pinned = pinned
                super().__init__(reader, device="cuda",
                                 host_budget_bytes=128 << 20,
                                 gpu_budget_bytes=0,
                                 workspace_bytes=256 << 20)

            def _source_bytes(self, absolute, count, *, pin_memory=False):
                if not self.probe_pinned:
                    return super()._source_bytes(absolute, count)
                if count > 128 << 20:
                    raise RuntimeError("probe pinned allocation exceeds cap")
                value = torch.empty(count, dtype=torch.uint8, pin_memory=True)
                if not value.is_pinned():
                    raise RuntimeError("pinning was requested but not available")
                view = np.frombuffer(self._mapping, dtype=np.uint8,
                                     count=count, offset=absolute)
                np.copyto(value.numpy(), view)
                del view
                self._counts["source_fetches"] += 1
                self._counts["source_fetch_bytes"] += count
                return value

        available, total = torch.cuda.mem_get_info()
        receipt["device_free_bytes_before"] = available
        receipt["device_total_bytes"] = total
        a = ProbeMemory(pinned=False)
        memories.append(a)
        b = ProbeMemory(pinned=True)
        memories.append(b)
        stores = {"pageable": a, "pinned": b}
        x = torch.linspace(-0.5, 0.5, info["input_width"], device="cuda")
        initial = {}
        for label, memory in stores.items():
            initial[label] = memory.projection(args.tensor, x)
        if not torch.equal(initial["pageable"], initial["pinned"]):
            raise RuntimeError("storage change altered fused projection output")
        hosts = {}
        for label, memory in stores.items():
            spec, key, absolute, size = memory._info(args.tensor)
            hosts[label] = memory._host[key]
            if hosts[label].is_pinned() != (label == "pinned"):
                raise RuntimeError("actual storage kind differs from benchmark label")
            if memory.stats()["gpu_resident_bytes"] != 0:
                raise RuntimeError("probe must stream identical bytes on every call")
        if not torch.equal(hosts["pageable"], hosts["pinned"]):
            raise RuntimeError("packed host buffers differ")
        receipt["packed_sha256"] = hashlib.sha256(hosts["pageable"].numpy()).hexdigest()
        receipt["packed_storage_bytes_equal"] = True
        receipt["full_projection_bitwise_equal"] = True

        sample_rows = min(32, info["output_width"])
        weights = reader.rows(args.tensor, start=0, count=sample_rows).astype(np.float64)
        products = weights * x.cpu().numpy().astype(np.float64)[None, :]
        oracle = products.sum(axis=1, dtype=np.float64)
        unit = np.finfo(np.float32).eps / 2
        rounds = 4 + math.ceil(info["input_width"] / 256) + 8
        gamma = rounds * unit / (1 - rounds * unit)
        bounds = gamma * np.abs(products).sum(axis=1) + unit * np.abs(oracle)
        errors = np.abs(initial["pageable"][:sample_rows].cpu().numpy().astype(np.float64) - oracle)
        receipt["independent_fp64_row_check"] = {
            "rows": sample_rows, "passed": bool(np.all(errors <= bounds)),
            "max_abs_error": float(errors.max()), "max_forward_error_bound": float(bounds.max())}
        if not receipt["independent_fp64_row_check"]["passed"]:
            raise RuntimeError("independent numerical gate failed")

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        def transfer(memory, host):
            torch.cuda.synchronize()
            started = time.perf_counter()
            start_event.record()
            packed = memory._window(absolute, 0, size, host, None)
            end_event.record()
            end_event.synchronize()
            elapsed = time.perf_counter() - started
            gpu_ms = start_event.elapsed_time(end_event)
            del packed
            return {"wall_seconds": elapsed, "cuda_event_ms": gpu_ms,
                    "effective_gb_per_second": size / elapsed / 1e9}

        for _ in range(2):
            for label, memory in stores.items():
                transfer(memory, hosts[label])
                memory.projection(args.tensor, x)
        data = {label: {"transfer": [], "projection": []} for label in stores}
        order = ["pageable", "pinned", "pinned", "pageable"] * args.cycles
        for label in order:
            data[label]["transfer"].append(transfer(stores[label], hosts[label]))
        for label in order:
            memory = stores[label]
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = memory.projection(args.tensor, x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            data[label]["projection"].append(elapsed)
            if not torch.equal(output, initial["pageable"]):
                raise RuntimeError("repeat projection no longer bitwise matches")
        receipt["measurement_order"] = order
        receipt["samples"] = data
        summary = {}
        for label in stores:
            transfer_seconds = [x["wall_seconds"] for x in data[label]["transfer"]]
            summary[label] = {
                "transfer_median_seconds": statistics.median(transfer_seconds),
                "transfer_min_seconds": min(transfer_seconds),
                "projection_median_seconds": statistics.median(data[label]["projection"]),
                "actual_host_pinned": hosts[label].is_pinned(),
                "stats": stores[label].stats()}
        receipt["summary"] = summary
        receipt["pinned_transfer_speedup"] = (
            summary["pageable"]["transfer_median_seconds"] /
            summary["pinned"]["transfer_median_seconds"])
        receipt["pinned_projection_speedup"] = (
            summary["pageable"]["projection_median_seconds"] /
            summary["pinned"]["projection_median_seconds"])
        for memory in memories:
            memory.assert_source()
        after = checkpoint.stat()
        receipt["source_identity_unchanged"] = identity == (
            after.st_size, after.st_mtime_ns, after.st_dev, after.st_ino)
        receipt["passed"] = receipt["source_identity_unchanged"]
    except BaseException as exc:
        receipt["error"] = type(exc).__name__ + ": " + str(exc)
        receipt["traceback"] = traceback.format_exc()
    finally:
        for memory in memories:
            memory.close()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(json.dumps({"receipt": str(destination), "passed": receipt["passed"],
                          "summary": receipt.get("summary"), "error": receipt.get("error")},
                         ensure_ascii=False))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


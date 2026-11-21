"""Compact one completed capacity receipt without rerunning any experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = "qin_full_ffn_source_capacity_20261121_r1.json"
SOURCE_SHA256 = "9e16155755a5798813dbac707ba5449a227c8057bd07c2a8c0f34f6db5f0c7f9"
SOURCE_BYTES = 2_164_543
OUTPUT_NAME = "qin_full_ffn_source_capacity_20261121_r1_compact.json"
READ_LIMIT_BYTES = 2_000_000
PACKED_SHA256 = "8e0a9772e414eaeae1c22b2f280ccd797e4682c8505f932e41556abb47131339"
PRESERVATION_FLAGS = ("analysis_source_unchanged", "historical_metadata_unchanged", "source_identity_unchanged")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def reject_constant(value):
        raise ValueError("nonfinite JSON constant: " + value)
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result
    # Python's integer parser retains nanosecond timestamps without a
    # JavaScript-number conversion or any loss above2**53.
    return json.loads(raw, parse_constant=reject_constant, object_pairs_hook=unique_object)


def validate_completed(receipt):
    if (not isinstance(receipt, dict) or receipt.get("schema") != "qin.full_ffn_source_capacity.v1"
            or receipt.get("completed") is not True
            or any(receipt.get(name) is not True for name in PRESERVATION_FLAGS)):
        raise ValueError("source receipt is not a completed preserved capacity run")
    groups = receipt.get("groups")
    if (not isinstance(groups, list) or len(groups) != 68
            or [group.get("group") for group in groups] != list(range(68))
            or any(not isinstance(group.get("cuts"), list)
                   or [cut.get("cut_after_sites") for cut in group["cuts"]] != list(range(1, 11))
                   for group in groups)):
        raise ValueError("source receipt lacks complete68-group/10-cut coverage")
    if (receipt.get("teacher_groups_decoded") != 68 or receipt.get("packed_bytes_read") != 50_135_040
            or receipt.get("packed_sha256") != PACKED_SHA256
            or receipt.get("complete_operator_coefficients_observed") != 89_128_960
            or not isinstance(receipt.get("capacity"), dict)):
        raise ValueError("source receipt lacks complete verified target/capacity evidence")


def compact_document(receipt, original_path, original_sha256, original_bytes):
    validate_completed(receipt)
    document = dict(provenance=dict(original_path=str(original_path),
        original_sha256=original_sha256, original_bytes=original_bytes,
        conversion="lossless parsed-semantic copy; JSON indentation only",
        experiment_reexecuted=False), receipt=receipt)
    raw = (json.dumps(document, indent=0, ensure_ascii=True, allow_nan=False)+"\n").encode("utf-8")
    restored = strict_json(raw)
    if restored != document or restored["receipt"] != receipt:
        raise ValueError("compact JSON roundtrip changed parsed receipt semantics")
    if len(raw) >= READ_LIMIT_BYTES:
        raise ValueError("compact receipt is still at or above the tool read limit")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT_NAME)
    args = parser.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith(".json"):
        raise ValueError("output must be a JSON basename")
    directory = ROOT / "benchmarks/results"
    source, output = directory / SOURCE_NAME, directory / args.output
    if source == output or output.exists():
        raise FileExistsError("preserve the original and every existing output receipt")
    if source.is_symlink() or not source.is_file() or source.stat().st_size != SOURCE_BYTES:
        raise ValueError("expected original regular receipt size differs")
    original = source.read_bytes()
    if sha256(original) != SOURCE_SHA256:
        raise ValueError("original receipt SHA-256 differs")
    receipt = strict_json(original)
    raw = compact_document(receipt, source, SOURCE_SHA256, len(original))
    if source.read_bytes() != original:
        raise ValueError("original receipt changed before compact copy creation")
    with output.open("xb") as handle:
        handle.write(raw)
    saved = output.read_bytes()
    if saved != raw or strict_json(saved)["receipt"] != receipt or source.read_bytes() != original:
        raise ValueError("saved compact copy or original preservation verification failed")
    print(json.dumps(dict(completed=receipt["completed"],
        preservation={name: receipt[name] for name in PRESERVATION_FLAGS},
        elapsed_seconds=receipt.get("elapsed_seconds"),
        rss_peak_bytes=receipt.get("rss_peak_bytes"), rss_growth_bytes=receipt.get("rss_growth_bytes"),
        capacity=receipt["capacity"], original_sha256=SOURCE_SHA256,
        compact_path=str(output), compact_bytes=len(saved), compact_sha256=sha256(saved),
        original_unchanged=True, parsed_receipt_roundtrip_equal=True), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

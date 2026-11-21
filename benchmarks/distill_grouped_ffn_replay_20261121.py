"""Run the frozen full-FFN experiment with a separately bound grouped schedule.

Only execution changes. The student, data, four routing controls, optimizer,
200 steps, validation selection, cumulative 300-second budget and .02 gates
remain those of the original trainer. Grouping changes FP32 evaluation order;
it is not a bitwise continuation of the earlier sequential run. Select a group
size only after the separate numerical and measured execution gates.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import distill_ffn_up_replay_20261121 as original
import ffn_grouped_contraction as grouped
from qin.activation_replay import file_digest

FROZEN_FILES = {
    "benchmarks/distill_ffn_up_replay_20261121.py": "58a262921fe906ded91e0e98b621aa5824ccf41e688d32e8655e145f545bdbbd",
    "benchmarks/ffn_output_local_student.py": "55c7a25ac09bbbb34c6bbc18fca09868a5fc848e2fcb5892054029e1df9f23e6",
    "benchmarks/ffn_replay_training_store.py": "cb7de11cd09261b9f6afaf0e12b61eefd1ed0a4c001fdfc7641ea016f2bc9a2c",
    "benchmarks/distill_learned_projection.py": "e45a02276e28aae3accd8ff0a7d77cfaf4c9ba516824da21dd699ab3b6e0159f",
    "benchmarks/ffn_grouped_contraction.py": "beedee50b6ac2b8d83dafcc02c8ee80c2cad54e6ea48e62fe2609ac707a95b2e",
}
SELF_PATH = "benchmarks/distill_grouped_ffn_replay_20261121.py"
OVERRIDES = ("recipe", "training_code_hashes", "predict", "backward_full_output")
_active = False


def source_hashes():
    """Pin every reused trainer/helper; bind this wrapper's current bytes."""
    observed = {name: file_digest(ROOT / name) for name in FROZEN_FILES}
    if observed != FROZEN_FILES:
        changed = sorted(name for name in observed if observed[name] != FROZEN_FILES[name])
        raise RuntimeError("frozen grouped training dependency changed: " + ", ".join(changed))
    observed[SELF_PATH] = file_digest(Path(__file__).resolve())
    return observed


@contextmanager
def grouped_execution(group_size):
    """Temporarily replace execution hooks; checkpoint/budget logic stays intact."""
    global _active
    if type(group_size) is not int or group_size not in (4, 8):
        raise ValueError("an explicit group size of 4 or 8 is required")
    if _active:
        raise RuntimeError("nested grouped execution is prohibited")
    if original.ROOT != ROOT:
        raise RuntimeError("original trainer belongs to a different project root")
    source_hashes()
    saved = {name: getattr(original, name) for name in OVERRIDES}

    def recipe():
        value = saved["recipe"]()
        value["execution"] = dict(schema="qin.grouped_ffn_execution.v1",
            group_size=group_size, banks_per_chunk=2, full_output_groups=68,
            workspace_cap_bytes=grouped.DEFAULT_WORKSPACE_BYTES,
            helper_sha256=FROZEN_FILES["benchmarks/ffn_grouped_contraction.py"],
            original_optimizer_and_recipe_preserved=True,
            evaluation_order="grouped FP32 contractions and gradient summation",
            bitwise_trajectory_equivalence=False,
            original_sequential_checkpoints_compatible=False,
            production_loader_available=False)
        return value

    def predict(student, inputs, features, check):
        import torch
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(inputs), original.BATCH):
                check("evaluate full target batch")
                outputs.append(grouped.predict_grouped(student,
                    inputs[start:start+original.BATCH], features[start:start+original.BATCH],
                    group_size=group_size, max_workspace_bytes=grouped.DEFAULT_WORKSPACE_BYTES,
                    check=check))
        return torch.cat(outputs)

    def backward(student, inputs, features, targets, scale, check):
        return grouped.backward_grouped_full_output(student, inputs, features, targets, scale,
            group_size=group_size, max_workspace_bytes=grouped.DEFAULT_WORKSPACE_BYTES, check=check)

    replacements = dict(recipe=recipe, training_code_hashes=source_hashes,
                        predict=predict, backward_full_output=backward)
    _active = True
    try:
        for name, replacement in replacements.items():
            setattr(original, name, replacement)
        yield
    finally:
        for name, previous in saved.items():
            setattr(original, name, previous)
        _active = False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run", required=True,
                        help="new grouped_* basename; all four controls share this run")
    parser.add_argument("--output", required=True)
    parser.add_argument("--control", choices=original.MODES, required=True)
    parser.add_argument("--group-size", type=int, choices=(4, 8), required=True)
    parser.add_argument("--max-seconds", type=int, default=330)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"grouped_[A-Za-z0-9][A-Za-z0-9_-]{0,55}", args.run):
        parser.error("use a separate grouped_* run name; preserve the sequential run")
    forwarded = ["--dataset", args.dataset, "--run", args.run, "--output", args.output,
                 "--control", args.control, "--max-seconds", str(args.max_seconds)]
    previous_argv = sys.argv
    try:
        with grouped_execution(args.group_size):
            sys.argv = [str(original.ROOT / "benchmarks/distill_ffn_up_replay_20261121.py"), *forwarded]
            # The original main retains every data/source check, lock, immutable
            # run-identity check, terminal-state rule, budget and receipt gate.
            return original.main()
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    raise SystemExit(main())

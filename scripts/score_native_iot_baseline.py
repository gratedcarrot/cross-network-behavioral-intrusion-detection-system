#!/usr/bin/env python3
"""Reconstructed A-model adapter for the two archived held-out IoT-23 cases.

The original baseline's read_iot(), features() and score_chunk() functions are
used unchanged. This file is a repository reconstruction, not a recovered
historical experiment runner. Full-capture replay must pass exact input/model/
feature hashes, population checks and the archived confusion-matrix check.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

MODEL_SHA256 = "4e0d2366688e2c0b24dd7f47351fc062a5adfaacaa0479b33d2f9a457ee38d4b"
FEATURE_SHA256 = "e466ea6c7302324102db7e121e45f4b0eebd2256e320156a1c505b7b761f241a"
CASES = {
    "mirai34": {
        "source_sha256": "7d1d052835439d77dae246b588d7628813bbdef21fdf3b323f4b3eb2c61ef146",
        "rows": 23145, "malicious": 21222, "benign": 1923,
        "cm": {"TP": 6956, "FN": 14266, "FP": 111, "TN": 1812},
        "evidence": "results/raw/IOT23_ONLY_VS_V9_MIRAI34_COMPARISON.json",
    },
    "hideandseek": {
        "source_sha256": "803577ecc31cd67293feffa04cd0f4e26866f5fd1ed4b79eba48229b22ed9546",
        "rows": 1008748, "malicious": 539473, "benign": 469275,
        "cm": {"TP": 534281, "FN": 5192, "FP": 43040, "TN": 426235},
        "evidence": "results/raw/IOT23_ONLY_VS_V9_HIDE_AND_SEEK_COMPARISON.json",
    },
}


def filehash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def require_hash(path, expected, label):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    actual = filehash(path)
    if actual != expected:
        raise ValueError(f"{label} checksum mismatch: {actual}; expected {expected}")
    return actual


def load_original_baseline(path):
    require_hash(path, FEATURE_SHA256, "original baseline feature module")
    spec = importlib.util.spec_from_file_location("archived_iot23_baseline_for_native_replay", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the original baseline module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(args):
    expected = CASES[args.case]
    source, model_path, code = (Path(x).expanduser().resolve() for x in (args.input, args.model, args.baseline_code))
    source_sha = require_hash(source, expected["source_sha256"], "original uncompressed IoT-23 capture")
    model_sha = require_hash(model_path, MODEL_SHA256, "frozen A model")
    baseline = load_original_baseline(code)
    # Loading occurs only after the archive identity checks above.
    import joblib
    bundle = joblib.load(model_path)
    if bundle.get("threshold") != .5:
        raise ValueError("The frozen A operating threshold must be 0.5")
    if len(bundle.get("feature_columns", [])) != 61:
        raise ValueError("The frozen A bundle must retain its 61-feature interface")
    df = baseline.read_iot(source)
    labels = df["ground_truth"].to_numpy(dtype="int8")
    counts = {"rows": len(df), "malicious": int((labels == 1).sum()),
              "benign": int((labels == 0).sum()), "unknown": int((labels < 0).sum())}
    if any(counts[k] != expected[k] for k in ("rows", "malicious", "benign")) or counts["unknown"]:
        raise ValueError(f"Population mismatch: {counts}")
    aggregate = {"overall": Counter(), "protocol": defaultdict(Counter),
                 "family": defaultdict(Counter), "raw_rows": 0}
    for start in range(0, len(df), args.chunk_size):
        part = df.iloc[start:start + args.chunk_size]
        # Ground truth is separated before the unchanged feature/scoring path.
        sensor = part.drop(columns=["ground_truth", "attack_family"])
        baseline.score_chunk(bundle, sensor, labels[start:start + len(part)],
                             part["proto"].astype(str).str.lower(),
                             part["attack_family"].astype(str), aggregate)
    cm = {key: int(aggregate["overall"][key]) for key in ("TP", "FN", "FP", "TN")}
    matched = cm == expected["cm"]
    overall = baseline.metrics(aggregate["overall"])
    overall["balanced_accuracy"] = (overall["recall"] + 1 - overall["fpr"]) / 2
    result = {"dataset": args.case, "model": "A: frozen IoT-only stateless LightGBM",
              "runner_status": "repository_reconstructed_adapter",
              "adapter_scope": "Unchanged original baseline parsing, features and scoring; complete original uncompressed capture",
              "evaluation_role": "within-IoT-23 held-out capture; not an independent outside-family network",
              "source_sha256": source_sha, "model_sha256": model_sha,
              "feature_module_sha256": FEATURE_SHA256, "threshold": .5,
              "no_target_training_or_threshold_tuning": True,
              "order_policy": "Original file order; this classifier is stateless and has no history/episode updates",
              "counts": counts, "overall": overall,
              "by_protocol": {key: baseline.metrics(value) for key, value in sorted(aggregate["protocol"].items())},
              "by_attack_family": {key: baseline.metrics(value) for key, value in sorted(aggregate["family"].items())},
              "archived_evidence": expected["evidence"],
              "expected_archived_confusion_matrix": expected["cm"],
              "archived_confusion_matrix_reproduced": matched,
              "status": "reproduced" if matched else "reproduction_mismatch"}
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"case": args.case, "counts": counts, "overall": overall,
                      "archived_confusion_matrix_reproduced": matched, "output": str(output)}, indent=2))
    if not matched:
        raise RuntimeError("Replay did not reproduce the archived A confusion matrix; the output is explicitly marked reproduction_mismatch")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default=str(root / "code/iot23_baseline/iot23_only_lightgbm.joblib"))
    parser.add_argument("--baseline-code", default=str(root / "code/iot23_baseline/iot23_single_source_baseline.py"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-size", type=int, default=25000)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Native baseline replay: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Recompute paper metrics from archived confusion matrices; no model inference.

Only Python's standard library is required. The default output directory is
generated/reproduced_results, leaving the versioned evidence unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

COUNTS = ("TP", "FN", "FP", "TN")
RATES = ("recall", "fpr", "balanced_accuracy", "precision", "f1")


def metrics(cm):
    """Use integer counts and return fractional rates; undefined rates are None."""
    if any(not isinstance(cm[k], int) or isinstance(cm[k], bool) or cm[k] < 0 for k in COUNTS):
        raise ValueError("Confusion counts must be nonnegative integers")
    tp, fn, fp, tn = (cm[k] for k in COUNTS)
    rec = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    return {**{k: cm[k] for k in COUNTS},
            "malicious": tp + fn, "benign": fp + tn,
            "recall": rec, "fpr": fpr,
            "balanced_accuracy": (rec + 1 - fpr) / 2 if rec is not None and fpr is not None else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def pointer_get(value, pointer):
    if not pointer:
        return value
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON pointer: {pointer}")
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def load_evidence(root):
    manifest = json.loads((root / "results/evidence_manifest.json").read_text(encoding="utf-8"))
    documents = {}
    for name, expected in manifest["files"].items():
        path = root / name
        if digest(path) != expected["sha256"]:
            raise ValueError(f"Archived evidence checksum differs: {name}")
        documents[name] = json.loads(path.read_text(encoding="utf-8"))
    return manifest, documents


def component_metrics(components, documents):
    total = dict.fromkeys(COUNTS, 0)
    for component in components:
        cm = pointer_get(documents[component["source_file"]], component["json_pointer"])
        part = metrics(cm)
        for k in COUNTS:
            total[k] += part[k]
    return metrics(total)


def compute_rows(manifest, documents):
    rows = []
    for entry in manifest["rows"]:
        cm = pointer_get(documents[entry["source_file"]], entry["json_pointer"])
        computed = metrics(cm)
        for key in RATES:
            if key in cm and cm[key] is not None and computed[key] is not None:
                if not math.isclose(float(cm[key]), computed[key], abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"Stored {key} differs at {entry['source_file']}:{entry['json_pointer']}")
        expected = manifest["populations"][entry["case"]]
        if (computed["malicious"], computed["benign"]) != (expected["malicious"], expected["benign"]):
            raise ValueError(f"Population mismatch: {entry['case']} {entry['model']}")
        rows.append({k: entry[k] for k in ("case", "model", "configuration", "role")} | computed |
                    {k: entry[k] for k in ("source_file", "json_pointer")})
    return rows


def protocol_rows(manifest, documents):
    result = []
    for entry in manifest["protocols"]:
        result.append({k: entry[k] for k in ("case", "model", "configuration", "protocol")} |
                      component_metrics(entry["components"], documents) |
                      {"source_components": json.dumps(entry["components"], separators=(",", ":"))})
    return result


def stage_rows(manifest, documents):
    result = []
    for entry in manifest["stages"]:
        cm = pointer_get(documents[entry["source_file"]], entry["json_pointer"])
        result.append(entry | metrics(cm))
    return result


def comparison_rows(rows):
    selected = {(r["case"], r["model"]): r for r in rows if r["role"].startswith("main_")}
    output = []
    for case in ("iot-sfc", "ctu-sme11", "ctu-idseval6", "ton-iot", "mirai34", "hideandseek"):
        for base in ("A", "B", "C"):
            if (case, base) not in selected:
                continue
            a, d = selected[(case, base)], selected[(case, "D")]
            output.append({"case": case, "comparison": f"D-minus-{base}",
                           "recall_change_pp": 100 * (d["recall"] - a["recall"]),
                           "fpr_change_pp": 100 * (d["fpr"] - a["fpr"]),
                           "specificity_gain_pp": 100 * (a["fpr"] - d["fpr"]),
                           "balanced_accuracy_change_pp": 100 * (d["balanced_accuracy"] - a["balanced_accuracy"]),
                           "precision_change_pp": 100 * (d["precision"] - a["precision"]),
                           "additional_TP": d["TP"] - a["TP"],
                           "avoided_FP": a["FP"] - d["FP"]})
    return output


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_committed(root, rows):
    path = root / "results/summary/metrics.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        committed = list(csv.DictReader(stream))
    key = lambda r: (r["case"], r["model"], r["configuration"])
    if len(rows) != len(committed) or {key(r) for r in rows} != {key(r) for r in committed}:
        raise ValueError("Committed summary has different rows")
    expected = {key(r): r for r in committed}
    for row in rows:
        other = expected[key(row)]
        for name in COUNTS + ("malicious", "benign"):
            if int(other[name]) != row[name]:
                raise ValueError(f"Count mismatch for {key(row)}: {name}")
        for name in RATES:
            old = float(other[name]) if other[name] else None
            new = row[name]
            if (old is None) != (new is None) or (old is not None and not math.isclose(old, new, rel_tol=0, abs_tol=1e-12)):
                raise ValueError(f"Metric mismatch for {key(row)}: {name}")
    return len(committed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="Also compare all recomputed rows against the committed metrics.csv")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    output = args.output_dir.resolve() if args.output_dir else root / "generated/reproduced_results"
    output.mkdir(parents=True, exist_ok=True)
    manifest, documents = load_evidence(root)
    rows = compute_rows(manifest, documents)
    protocols = protocol_rows(manifest, documents)
    stages = stage_rows(manifest, documents)
    deltas = comparison_rows(rows)
    verified = compare_committed(root, rows) if args.check else None
    for name, table in (("metrics", rows), ("protocol_metrics", protocols), ("stage_metrics", stages), ("comparisons", deltas)):
        write_csv(output / f"{name}.csv", table)
    payload = {"schema_version": 1, "metric_units": "fractions", "models": manifest["models"],
               "populations": manifest["populations"], "rows": rows,
               "protocols": protocols, "stages": stages, "comparisons": deltas,
               "missing_results": manifest["missing_results"]}
    (output / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    verification = {"raw_files_verified": len(documents), "rows_recomputed": len(rows),
                    "protocol_rows_recomputed": len(protocols), "stage_rows_recomputed": len(stages),
                    "committed_rows_matched": verified, "model_inference_performed": False,
                    "data_download_performed": False}
    (output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verification, indent=2))
    print(f"Output: {output}")


if __name__ == "__main__":
    main()

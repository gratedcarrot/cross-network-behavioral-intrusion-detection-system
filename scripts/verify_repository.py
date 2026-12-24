#!/usr/bin/env python3
"""Check archived source/evidence identities and fitted-artifact availability."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relative_file(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Manifest path escapes repository: {name}")
    if not path.is_file():
        raise ValueError(f"Missing file: {name}")
    return path


def verify(root=ROOT, required_models=(), release_snapshot=False):
    root = Path(root).resolve()
    report = {"status": "passed", "archived_source_files": 0,
              "archived_result_files": 0, "parsed_python_files": 0, "models": {}}
    source = json.loads((root / "code/SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for item in source["files"]:
        path = relative_file(root, "code/" + item["path"])
        if digest(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Archived source identity differs: code/{item['path']}")
        report["archived_source_files"] += 1

    evidence = json.loads((root / "results/evidence_manifest.json").read_text(encoding="utf-8"))
    for name, expected in evidence["files"].items():
        if digest(relative_file(root, name)) != expected["sha256"]:
            raise ValueError(f"Archived result identity differs: {name}")
        report["archived_result_files"] += 1

    artifacts = json.loads((root / "models/artifacts.json").read_text(encoding="utf-8"))
    for name, artifact in artifacts["models"].items():
        path = root / artifact["path"]
        if not path.is_file():
            if artifact["included_in_initial_snapshot"] or name in required_models:
                raise ValueError(f"Required original {name} artifact is missing: {artifact['path']}")
            report["models"][name] = "not included; original import required for exact replay"
            continue
        if digest(path) != artifact["sha256"]:
            raise ValueError(f"Original {name} model checksum differs: {artifact['path']}")
        report["models"][name] = "present and identity verified"
    for name, artifact in artifacts["feature_modules"].items():
        if digest(relative_file(root, artifact["path"])) != artifact["sha256"]:
            raise ValueError(f"Pinned feature module checksum differs: {name}")

    for directory in ("code", "scripts", "tests"):
        for path in sorted((root / directory).rglob("*.py")):
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path.relative_to(root)))
            report["parsed_python_files"] += 1

    if release_snapshot:
        records = (root / "CHECKSUMS.sha256").read_text(encoding="utf-8").splitlines()
        for line in records:
            if not line.strip():
                continue
            expected, name = line.split("  ", 1)
            if digest(relative_file(root, name)) != expected:
                raise ValueError(f"Initial release snapshot differs: {name}")
        report["release_snapshot_files"] = len(records)
    report["scope"] = "File integrity and syntax checks; no fitting, model deserialization or dataset inference"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-models", nargs="*", choices=list("ABCD"), default=[])
    parser.add_argument("--release-snapshot", action="store_true", help="Also verify the complete initial ZIP snapshot")
    args = parser.parse_args()
    try:
        report = verify(required_models=args.require_models, release_snapshot=args.release_snapshot)
    except (OSError, ValueError, KeyError, SyntaxError) as exc:
        parser.exit(2, "Verification failed: " + str(exc) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

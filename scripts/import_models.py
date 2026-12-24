#!/usr/bin/env python3
"""Import the original B/C model bytes without deserializing them."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_sources(manifest, sources, root=ROOT):
    plan = []
    for model, source in sources.items():
        artifact = manifest["models"][model]
        source = Path(source).expanduser().resolve()
        if not source.is_file():
            raise ValueError(f"Original {model} file not found: {source}")
        actual = digest(source)
        if actual != artifact["sha256"]:
            raise ValueError(f"{model} source checksum mismatch: {actual}; expected {artifact['sha256']}")
        destination = root / artifact["path"]
        if destination.exists() and digest(destination) != actual:
            raise ValueError(f"Destination already contains different bytes: {destination}")
        plan.append((model, source, destination, artifact))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--B", type=Path)
    parser.add_argument("--C", type=Path)
    parser.add_argument("--discover", action="store_true", help="Check the two recorded home-relative experiment paths")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "models/artifacts.json").read_text(encoding="utf-8"))
    sources = {key: value for key, value in (('B', args.B), ('C', args.C)) if value is not None}
    if args.discover:
        for key in ("B", "C"):
            sources.setdefault(key, Path.home() / manifest["models"][key]["recorded_home_relative_path"])
    if not sources:
        parser.error("Specify --B, --C, or --discover")
    try:
        plan = verified_sources(manifest, sources)
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + "\nNo model was imported.\n")

    receipt = {"schema_version": 1, "models": {}}
    receipt_path = ROOT / "models/external/import_receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    for key, source, destination, artifact in plan:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            fd, temporary = tempfile.mkstemp(prefix=".model-import-", dir=destination.parent)
            os.close(fd)
            try:
                shutil.copyfile(source, temporary)
                if digest(Path(temporary)) != artifact["sha256"]:
                    raise ValueError(f"Copy verification failed for {key}")
                os.replace(temporary, destination)
            finally:
                if Path(temporary).exists():
                    Path(temporary).unlink()
        receipt["models"][key] = {"path": artifact["path"], "sha256": digest(destination), "bytes": destination.stat().st_size}
        print(f"Verified {key}: {artifact['path']}")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Import complete. Run scripts/verify_repository.py --require-models A B C D.")


if __name__ == "__main__":
    main()

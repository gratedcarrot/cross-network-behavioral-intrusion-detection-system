#!/usr/bin/env python3
"""Plan or execute the archived experiment commands with explicit local paths.

The orchestrator uses only the Python standard library. It never imports an ML
package for list/plan and never chooses a refitted model as a frozen artifact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

PROTECTED = ("code", "models", "results", "provenance", "paper", "figures", "configs",
             "scripts", "tests", "docs", "data/raw")


def read_catalog(root):
    return json.loads((root / "configs/experiments.json").read_text(encoding="utf-8"))


def resolve_path(root, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Every configured path must be a nonempty string")
    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def path_within(path, directory):
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def configuration(root, catalog, config_path=None):
    paths = dict(catalog["default_paths"])
    if config_path is not None:
        local = json.loads(config_path.read_text(encoding="utf-8"))
        if local.get("schema_version") != 1 or not isinstance(local.get("paths"), dict):
            raise ValueError("Local config must contain schema_version: 1 and a paths object")
        unknown = sorted(set(local["paths"]) - set(paths))
        if unknown:
            raise ValueError("Unknown or fixed path keys in local config: " + ", ".join(unknown))
        paths.update(local["paths"])
    paths.update(catalog["fixed_paths"])
    return {key: str(resolve_path(root, value)) for key, value in paths.items()}


def output_errors(root, spec, context):
    errors = []
    inputs = [Path(context[k]) for k in spec.get("input_paths", {})]
    for key, kind in spec.get("outputs", {}).items():
        path = Path(context[key])
        if path == root or path == Path(path.anchor):
            errors.append(f"Output {key} must name a dedicated file or directory, not {path}")
        for name in PROTECTED:
            if path_within(path, root / name):
                errors.append(f"Output {key} would overwrite versioned code/evidence or raw data: {path}")
                break
        if path.exists() and path_within(path, root) and not any(
                path_within(path, root / allowed) for allowed in ("generated", "data/prepared")):
            errors.append(f"Output {key} would replace an existing repository file or directory outside generated/ or data/prepared/: {path}")
        if path in inputs:
            errors.append(f"Output {key} is also an input path: {path}")
        if kind == "directory" and any(path_within(p, path) for p in inputs):
            errors.append(f"Output directory {key} contains an input path: {path}")
        if spec.get("refit") and not path_within(path, root / "generated/refits"):
            errors.append(f"Refit output {key} must stay under generated/refits; it cannot replace a frozen artifact")
    return errors


def make_plan(root, catalog, name, config_path=None, output_override=None, verify_hashes=False):
    if name not in catalog["steps"]:
        raise ValueError(f"Unknown experiment {name!r}; run 'list' for the available steps")
    spec = catalog["steps"][name]
    context = configuration(root, catalog, config_path)
    context["OUTPUT_JSON"] = str(root / "generated/runs" / name / "results.json")
    context["TMP_DIR"] = str(root / "generated/tmp" / name)
    if output_override is not None:
        key = spec.get("custom_output_key")
        if not key or spec.get("refit"):
            raise ValueError(f"{name} uses a refit or multi-output layout; configure its output path keys instead of --output")
        context[key] = str(resolve_path(root, str(output_override)))
    try:
        argv = [part.format_map(context) for part in spec["argv"]]
    except KeyError as exc:
        raise ValueError(f"Unresolved command path: {exc.args[0]}") from exc
    if argv[0] == "python":
        argv[0] = sys.executable
    elif argv[0] == "bash":
        argv[0] = shutil.which("bash") or "bash"
    else:
        raise ValueError("Only the recorded Python and Bash entry points are supported")
    errors = output_errors(root, spec, context)
    script = Path(argv[1])
    if not script.is_file():
        errors.append(f"Missing entry-point script: {script}")
    if argv[0] == "bash" and shutil.which("bash") is None:
        errors.append("Bash is required by the archived 48-cell TQH runner; use Linux or WSL")
    for key, kind in spec.get("input_paths", {}).items():
        path = Path(context[key])
        if kind == "file" and not path.is_file():
            errors.append(f"Missing input file {key}: {path}")
        elif kind == "directory" and not path.is_dir():
            errors.append(f"Missing input directory {key}: {path}")
    checks = []
    for model in spec.get("models", []):
        rule = catalog["frozen_models"][model]
        key, expected = rule["path_key"], rule["sha256"]
        path = Path(context[key])
        checks.append({"kind": "frozen_model", "model": model, "path": str(path), "expected_sha256": expected})
        if not path.is_file():
            tail = (" The original B/C artifact is not included; import the matching archived file. "
                    "A newly refitted model is not substituted automatically.") if model in ("B", "C") else ""
            errors.append(f"Missing frozen model {model} ({key}): {path}.{tail}")
        elif verify_hashes:
            actual = hash_file(path)
            checks[-1]["actual_sha256"] = actual
            if actual != expected:
                errors.append(f"Frozen model {model} checksum mismatch: {actual}; expected {expected}. Refit outputs are not archived frozen models.")
    for key in spec.get("hash_inputs", []):
        path, expected = Path(context[key]), catalog["input_sha256"][key]
        checks.append({"kind": "source_or_feature_input", "path_key": key, "path": str(path), "expected_sha256": expected})
        if not path.is_file():
            if key not in spec.get("input_paths", {}):
                errors.append(f"Missing required source/feature file {key}: {path}")
        elif verify_hashes:
            actual = hash_file(path)
            checks[-1]["actual_sha256"] = actual
            if actual != expected:
                errors.append(f"Input {key} checksum mismatch: {actual}; expected {expected}")
    return {"step": name, "phase": spec["phase"], "description": spec["description"],
            "argv": argv, "working_directory": str(root),
            "inputs": {key: context[key] for key in spec.get("input_paths", {})},
            "outputs": {key: {"path": context[key], "kind": kind} for key, kind in spec.get("outputs", {}).items()},
            "checks": checks, "hashes_checked": verify_hashes,
            "suggested_previous_steps": spec.get("depends_on", []), "notes": spec.get("notes", []),
            "ready": not errors, "problems": errors}


def print_plan(plan, as_json=False):
    if as_json:
        print(json.dumps(plan, indent=2))
        return
    print(f"{plan['step']}: {plan['description']}")
    print("Command:", shlex.join(plan["argv"]))
    print("Working directory:", plan["working_directory"])
    for key, value in plan["outputs"].items():
        print(f"Output {key} ({value['kind']}): {value['path']}")
    if plan["suggested_previous_steps"]:
        print("Preparation/prior steps:", ", ".join(plan["suggested_previous_steps"]))
    if not plan["hashes_checked"] and plan["checks"]:
        print("Frozen-model and source/feature checksums will be verified before run.")
    for note in plan["notes"]:
        print("Note:", note)
    for problem in plan["problems"]:
        print("Blocked:", problem)
    print("Path readiness:", "ready" if plan["ready"] else "required inputs/artifacts missing or invalid")


def execute_plan(root, plan):
    if not plan["ready"] or not plan["hashes_checked"]:
        raise ValueError("Execution requires a successful preflight with checksum verification")
    for value in plan["outputs"].values():
        path = Path(value["path"])
        (path if value["kind"] == "directory" else path.parent).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # The preserved shell runner invokes `python`; keep it in the active environment.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    started = datetime.now(timezone.utc)
    result = subprocess.run(plan["argv"], cwd=root, env=env, check=False)
    receipt = {"step": plan["step"], "argv": plan["argv"],
               "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
               "returncode": result.returncode, "preflight": plan,
               "note": "This receipt records command execution, not a claim that every numerical result reproduced."}
    log_dir = root / "generated/run_logs" / plan["step"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / (started.strftime("%Y%m%dT%H%M%S.%fZ") + ".json")
    log.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Execution receipt: {log}")
    return result.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("list", help="List available steps without loading ML libraries")
    listing.add_argument("--json", action="store_true")
    for action in ("plan", "run"):
        cmd = sub.add_parser(action)
        cmd.add_argument("step")
        cmd.add_argument("--config", type=Path, required=(action == "run"),
                         help="Local JSON paths config; relative paths resolve against the repository root")
        cmd.add_argument("--output", type=Path, help="Override the ordinary single-result output file")
        if action == "plan":
            cmd.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        catalog = read_catalog(root)
        if args.action == "list":
            entries = [{"step": name, "phase": spec["phase"], "description": spec["description"]}
                       for name, spec in catalog["steps"].items()]
            if args.json:
                print(json.dumps(entries, indent=2))
            else:
                for item in entries:
                    print(f"{item['step']:<34} {item['phase']:<8} {item['description']}")
            return 0
        config = resolve_path(root, str(args.config)) if args.config else None
        plan = make_plan(root, catalog, args.step, config, args.output, verify_hashes=args.action == "run")
        print_plan(plan, getattr(args, "json", False))
        if args.action == "plan":
            return 0
        if not plan["ready"]:
            return 2
        return execute_plan(root, plan)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Experiment runner: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

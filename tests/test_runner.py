"""Portable orchestration checks; no full-dataset replay is performed."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_script("run_experiment")


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = runner.read_catalog(ROOT)

    def local_config(self, directory, **paths):
        file = Path(directory) / "paths.json"
        file.write_text(json.dumps({"schema_version": 1, "paths": paths}), encoding="utf-8")
        return file

    def test_list_without_site_packages(self):
        result = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/run_experiment.py"), "list", "--json"],
                                check=True, capture_output=True, text=True)
        rows = json.loads(result.stdout)
        self.assertEqual(len(rows), 36)
        self.assertIn("score_A_hideandseek", {r["step"] for r in rows})

    def test_plan_without_site_packages_or_dataset(self):
        result = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/run_experiment.py"),
                                 "plan", "score_A_mirai34", "--json"],
                                check=True, capture_output=True, text=True)
        plan = json.loads(result.stdout)
        self.assertFalse(plan["hashes_checked"])
        self.assertIn("mirai34", plan["argv"])

    def test_every_template_resolves(self):
        for name in self.catalog["steps"]:
            with self.subTest(step=name):
                plan = runner.make_plan(ROOT, self.catalog, name)
                self.assertFalse(any("{" in token or "}" in token for token in plan["argv"]))
                self.assertTrue(Path(plan["argv"][1]).is_file())

    def test_external_models_do_not_default_to_refits(self):
        context = runner.configuration(ROOT, self.catalog)
        for model in ("B", "C"):
            self.assertIn("models/external", Path(context[f"{model}_MODEL"]).as_posix())
            self.assertNotIn("generated/refits", context[f"{model}_MODEL"])

    def test_ctu13_outputs_feed_comparison_directly(self):
        comparison = runner.make_plan(ROOT, self.catalog, "compare_ctu13")
        for model in ("A", "D"):
            score = runner.make_plan(ROOT, self.catalog, f"score_ctu13_{model}")
            key = f"CTU13_{model}_JSON"
            self.assertEqual(score["outputs"][key]["path"], comparison["inputs"][key])

    def test_output_path_is_one_argument(self):
        output = Path("generated/with spaces/results;literal.json")
        plan = runner.make_plan(ROOT, self.catalog, "score_A_mirai34", output_override=output)
        self.assertEqual(plan["argv"][-1], str((ROOT / output).resolve()))

    def test_multioutput_step_rejects_file_override(self):
        with self.assertRaisesRegex(ValueError, "multi-output"):
            runner.make_plan(ROOT, self.catalog, "score_tqh_A", output_override=Path("generated/x.json"))

    def test_fixed_code_model_paths_cannot_be_overridden(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.local_config(directory, D_MODEL="generated/refits/D/fresh.joblib")
            with self.assertRaisesRegex(ValueError, "fixed path keys"):
                runner.make_plan(ROOT, self.catalog, "score_D_ton", config_path=config)

    def test_refit_cannot_overwrite_frozen_model(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.local_config(directory, A_REFIT_OUTPUT="code/iot23_baseline/iot23_only_lightgbm.joblib")
            plan = runner.make_plan(ROOT, self.catalog, "train_A", config_path=config)
            self.assertFalse(plan["ready"])
            self.assertTrue(any("generated/refits" in p for p in plan["problems"]))

    def test_output_cannot_overwrite_archived_results(self):
        plan = runner.make_plan(ROOT, self.catalog, "score_A_mirai34",
                                output_override=Path("results/raw/V9_MIRAI34_RESULTS.json"))
        self.assertFalse(plan["ready"])
        self.assertTrue(any("versioned code/evidence" in p for p in plan["problems"]))

    def test_output_cannot_overwrite_imported_models(self):
        plan = runner.make_plan(ROOT, self.catalog, "score_A_mirai34",
                                output_override=Path("models/external/iot23_cic2017_stateless_lightgbm.joblib"))
        self.assertFalse(plan["ready"])
        self.assertTrue(any("versioned code/evidence" in p for p in plan["problems"]))

    def test_existing_repository_root_files_are_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("README.md", "requirements.txt"):
                with self.subTest(file=name):
                    path = root / name; path.write_text("repository file", encoding="utf-8")
                    errors = runner.output_errors(root, {"outputs": {"OUTPUT_JSON": "file"}},
                                                  {"OUTPUT_JSON": str(path)})
                    self.assertTrue(any("existing repository file" in e for e in errors))

    def test_wrong_frozen_model_hash_blocks_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); model = base / "wrong.joblib"; model.write_bytes(b"not an archived model")
            prepared = base / "prepared"; prepared.mkdir()
            config = self.local_config(directory, B_MODEL=str(model), IOT_SFC_PREPARED=str(prepared))
            plan = runner.make_plan(ROOT, self.catalog, "score_B_iot_sfc", config_path=config, verify_hashes=True)
            self.assertFalse(plan["ready"])
            self.assertTrue(any("Frozen model B checksum mismatch" in p for p in plan["problems"]))
            with self.assertRaisesRegex(ValueError, "successful preflight"):
                runner.execute_plan(ROOT, plan)

    def test_missing_original_c_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.local_config(directory, C_MODEL=str(Path(directory) / "missing.joblib"))
            plan = runner.make_plan(ROOT, self.catalog, "score_C_iot_sfc", config_path=config)
            self.assertTrue(any("not substituted automatically" in p for p in plan["problems"]))

    def test_execution_uses_argument_list_without_shell(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            argv = [sys.executable, str(root / "script with spaces.py"), "--value", "literal;data"]
            plan = {"ready": True, "hashes_checked": True, "step": "unit_only",
                    "argv": argv, "outputs": {"OUTPUT_JSON": {"path": str(root / "generated/result.json"), "kind": "file"}}}
            with mock.patch.object(runner.subprocess, "run", return_value=subprocess.CompletedProcess(argv, 0)) as invoke:
                self.assertEqual(runner.execute_plan(root, plan), 0)
                self.assertEqual(invoke.call_args.args[0], argv)
                self.assertNotIn("shell", invoke.call_args.kwargs)

    def test_native_adapter_help_without_ml(self):
        result = subprocess.run([sys.executable, "-S", str(ROOT / "scripts/score_native_iot_baseline.py"), "--help"],
                                check=True, capture_output=True, text=True)
        self.assertIn("Reconstructed", result.stdout)
        self.assertNotIn("--smoke-test", result.stdout)


class NativeBaselineSmokeTests(unittest.TestCase):
    @unittest.skipUnless(all(importlib.util.find_spec(x) is not None for x in ("lightgbm", "joblib", "numpy", "pandas")),
                         "ML dependencies are not installed; orchestration checks remain available")
    def test_archived_model_and_features_on_synthetic_records(self):
        adapter = load_script("score_native_iot_baseline")
        model_path = ROOT / "code/iot23_baseline/iot23_only_lightgbm.joblib"
        code = ROOT / "code/iot23_baseline/iot23_single_source_baseline.py"
        adapter.require_hash(model_path, adapter.MODEL_SHA256, "frozen A model")
        baseline = adapter.load_original_baseline(code)
        import joblib
        import pandas as pd
        model = joblib.load(model_path)
        frame = pd.DataFrame([{"proto": "tcp", "conn_state": "S0", "service": "-", "history": "S"},
                              {"proto": "udp", "conn_state": "SF", "service": "dns", "history": "Dd"}])
        features = baseline.features(frame)
        self.assertEqual(list(features.columns), model["feature_columns"])
        self.assertEqual(features.shape, (2, 61))
        probability = model["estimator"].predict_proba(features, num_threads=1)
        self.assertEqual(probability.shape, (2, 2))
        self.assertTrue(((probability >= 0) & (probability <= 1)).all())


if __name__ == "__main__":
    unittest.main()

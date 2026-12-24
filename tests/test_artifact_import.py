"""Artifact checks must fail before accepting mismatched source/destination bytes."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/import_models.py"
spec = importlib.util.spec_from_file_location("research_model_import", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ImportIdentityTests(unittest.TestCase):
    def fixture(self, root):
        source = root / "source.joblib"
        source.write_bytes(b"synthetic artifact fixture; not a serialized estimator")
        expected = hashlib.sha256(source.read_bytes()).hexdigest()
        return source, {"models": {"B": {"path": "models/external/B.joblib", "sha256": expected}}}

    def test_mismatch_rejected_before_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, manifest = self.fixture(root)
            source.write_bytes(b"different artifact")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                module.verified_sources(manifest, {"B": source}, root)
            self.assertFalse((root / "models").exists())

    def test_different_existing_artifact_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, manifest = self.fixture(root)
            destination = root / "models/external/B.joblib"
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"existing distinct research artifact")
            with self.assertRaisesRegex(ValueError, "already contains different bytes"):
                module.verified_sources(manifest, {"B": source}, root)
            self.assertEqual(destination.read_bytes(), b"existing distinct research artifact")

    def test_identical_existing_artifact_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, manifest = self.fixture(root)
            destination = root / "models/external/B.joblib"
            destination.parent.mkdir(parents=True)
            destination.write_bytes(source.read_bytes())
            self.assertEqual(len(module.verified_sources(manifest, {"B": source}, root)), 1)


if __name__ == "__main__":
    unittest.main()

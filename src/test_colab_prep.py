"""Regression tests for Colab bundle integrity, disjointness, and Modelfile contract."""

import json
import tempfile
import unittest
from pathlib import Path

from src.colab_prep import BUNDLE_DIR, build_bundle
from src.review import read


class ColabPrepTests(unittest.TestCase):
    def test_bundle_disjoint_and_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "bundle"
            manifest = build_bundle(dest)
            self.assertEqual(manifest["train_count"], 200)
            self.assertEqual(manifest["dev_loss_count"], 3)
            self.assertEqual(manifest["dev_eval_count"], 21)
            self.assertEqual(manifest["holdout_protected"], 50)
            self.assertFalse(manifest["training_started"])

            train_rows = read(dest / "train_200.jsonl")
            dev_loss = read(dest / "dev_loss_3.jsonl")
            dev_eval = read(dest / "dev_eval_21.jsonl")

            self.assertFalse({r["group"] for r in train_rows} & {r["group"] for r in dev_eval})
            self.assertFalse({r["position"] for r in train_rows} & {r["position"] for r in dev_eval})
            self.assertTrue({r["group"] for r in dev_loss}.issubset({r["group"] for r in dev_eval}))

            # Verify valid notebook structure and Modelfile renderer/parser
            nb = json.loads((dest / "chess_coach_qwen35_colab.ipynb").read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 7)
            modelfile = (dest / "Modelfile.ollama").read_text(encoding="utf-8")
            self.assertIn("RENDERER qwen3.5", modelfile)
            self.assertIn("PARSER qwen3.5", modelfile)

    def test_existing_bundle_matches_manifest(self):
        if not (BUNDLE_DIR / "manifest.json").exists():
            self.skipTest("bundle not built yet")
        manifest = json.loads((BUNDLE_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["train_count"], 200)
        self.assertEqual(manifest["dev_eval_count"], 21)


if __name__ == "__main__":
    unittest.main()

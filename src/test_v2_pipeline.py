"""Regression tests for v2 balanced release, v2 Colab bundle, and strategic baseline integrity."""

import json
import tempfile
import unittest
from pathlib import Path

from src.colab_prep_v2 import BUNDLE_V2, build_bundle_v2
from src.review import read
from src.splits import OUT


class V2PipelineTests(unittest.TestCase):
    def test_release_1000_preserved_immutable(self):
        manifest = json.loads((OUT / "v2/release_1000/manifest.json").read_bytes())
        self.assertEqual(
            manifest["sha256"],
            "fa65a664821d81b41b5943778edc2ee40342483872816bdda676b911a05a9e7e",
        )

    def test_base_and_v1_strategic_summaries_present(self):
        v1 = json.loads((OUT / "v2/strategic_v1/summary.json").read_bytes())
        base = json.loads((OUT / "v2/strategic_base/summary.json").read_bytes())
        self.assertEqual(v1["overall"]["passed"], 13)
        self.assertEqual(base["overall"]["passed"], 26)
        self.assertEqual(v1["prompts_sha256"], base["prompts_sha256"])

    def test_colab_bundle_v2_disjoint_and_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "bundle_v2"
            manifest = build_bundle_v2(dest)
            self.assertEqual(manifest["train_count"], 1100)
            self.assertEqual(manifest["dev_strategic_count"], 100)
            self.assertEqual(manifest["dev_tactical_count"], 3)
            self.assertTrue(manifest["disjoint_verified"])
            nb = json.loads((dest / "chess_coach_qwen35_v2_colab.ipynb").read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            mf = (dest / "Modelfile.v2.ollama").read_text(encoding="utf-8")
            self.assertIn("RENDERER qwen3.5", mf)
            self.assertIn("qwen3.5-9b-chess-coach-v2-Q4_K_M.gguf", mf)
            rows = read(dest / "train_v2.jsonl")
            self.assertEqual(len({r["group"] for r in rows}), 1100)
            self.assertEqual(len({r["position"] for r in rows}), 1100)

    def test_saved_bundle_v2_exists(self):
        if not (BUNDLE_V2 / "manifest.json").exists():
            self.skipTest("bundle_v2 not generated yet")
        m = json.loads((BUNDLE_V2 / "manifest.json").read_bytes())
        self.assertEqual(m["train_count"], 1100)


if __name__ == "__main__":
    unittest.main()

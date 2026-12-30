"""CPU checks for the published method, independent of the trained models."""
from importlib import import_module
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import evaluate_open_world as evaluator
from scripts.verify_published_results import verify_shape_aware


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "releases" / "shape-aware"
prior = import_module("releases.shape-aware.source.prior")


class PublicationTests(unittest.TestCase):
    def test_reference_and_evidence_are_bound_to_the_same_fit(self):
        manifest = json.loads((ROOT / "results/published-files.json").read_bytes())
        study = json.loads((PACKAGE / "current.json").read_bytes())
        self.assertEqual(verify_shape_aware(ROOT, manifest), len(study["source"]))
        self.assertEqual(study["seed_slots"], list(prior.SEED_SLOTS))
        weights = json.loads((PACKAGE / "source/weights.json").read_bytes())
        self.assertEqual(study["selected_step"], weights["selected"]["selected_step"])
        self.assertEqual(study["source"]["releases/shape-aware/source/theta.npy"], weights["theta_sha256"])
        self.assertFalse(study["scientific_success"])
        self.assertEqual(study["mechanism_failed_checks"], 8)
        with self.assertRaisesRegex(SystemExit, "Unexpected Shape-Aware manifest"):
            verify_shape_aware(ROOT, dict(manifest, current_release_sha256="0" * 64))

    def test_external_package_is_checked_before_loading_models(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            (package / "admission.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "admission.json"):
                prior.check_prior(package)

    def test_native_probability_and_candidate_selection(self):
        visible = np.zeros((3, 4), bool)
        visible[1, 2] = True
        crop = np.full((2, 3), .25, dtype=np.float64)
        canvas = prior.project_crop(crop, (1, 0, 4, 2), visible)
        probability, support = prior.project_prior(canvas.astype(np.float32), visible, (0, 2, 1, 4), (3, 2))
        self.assertEqual(canvas.dtype, np.float64)
        self.assertEqual(probability.dtype, np.float32)
        self.assertEqual(probability[1, 1], 1)
        scores = prior.score_masks(probability, [np.zeros_like(support), support, support])
        self.assertIsNone(scores[0])
        self.assertAlmostEqual(scores[1], 1 / 2.25)
        self.assertEqual(prior.choose(scores), (1, False))
        self.assertEqual(prior.choose([None] * 8), (0, True))
        with self.assertRaisesRegex(ValueError, "double-precision"):
            prior.project_crop(crop.astype(np.float32), (1, 0, 4, 2), visible)

    def test_baseline_and_surface_worker_options(self):
        flags = ["--dataset-root", "data", "--output-dir", "run", "--repo-dir", "model",
                 "--pipeline-profile", "released-sam"]
        baseline = evaluator.worker_command(evaluator.parse_args(flags))
        self.assertNotIn("--surface-freeze", baseline)
        options = ["--surface-freeze", "policy.json", "--surface-dreamsim-cache", "features"]
        surface = evaluator.worker_command(evaluator.parse_args(flags + options))
        self.assertIn("--surface-freeze", surface)
        self.assertIn("--surface-dreamsim-cache", surface)
        self.assertFalse(any(value.startswith("--shape") for value in surface))

    def test_general_evaluator_rejects_dedicated_generation_results(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "run_config.json"
            config.write_text(json.dumps({"shape_policy": {"method": "shape-aware"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "original generation"):
                evaluator.main(["--dataset-root", directory, "--output-dir", directory, "--score-only"])


if __name__ == "__main__":
    unittest.main()

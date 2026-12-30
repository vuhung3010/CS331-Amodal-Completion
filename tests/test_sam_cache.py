"""Correctness tests for the experimental SAM speed adapter (small CPU models)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from amodal_benchmark.sam_cache import ImageEmbeddingCache, InitializationReplay, cached_sam


@unittest.skipIf(torch is None, "PyTorch required for real RNG checks")
class InitializationTests(unittest.TestCase):
    def test_uniform_acceleration_preserves_mixed_draw_order_and_float64(self):
        counts = []
        def advance(count):
            counts.append(count)
            torch.empty(count, dtype=torch.float32).uniform_()
        def construct():
            torch.empty(11).uniform_(-2, 2)
            torch.empty(13).uniform_(0, 1)
            torch.empty(7).normal_()
            torch.empty(5, dtype=torch.float64).uniform_()
            torch.randn(3)
            torch.empty(17).uniform_()
        replay = InitializationReplay(advance_uniform=advance)
        with replay.record():
            construct()
        self.assertEqual(counts, [24, 17])
        torch.manual_seed(9123)
        before = torch.get_rng_state()
        construct()
        expected = torch.get_rng_state()
        torch.set_rng_state(before)
        replay.replay()
        self.assertTrue(torch.equal(torch.get_rng_state(), expected))

    def test_replay_matches_constructor_across_seeds_and_normal_tail(self):
        def construct():
            torch.nn.Linear(9, 5)
            torch.nn.Embedding(3, 7)
            torch.randn((2, 3))
        replay = InitializationReplay()
        with replay.record():
            construct()
        for seed in (0, 91, 2147483647):
            torch.manual_seed(seed)
            torch.randn(1)
            before = torch.get_rng_state()
            construct()
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            replay.replay()
            self.assertTrue(torch.equal(torch.get_rng_state(), after))

    def test_unrecorded_draw_is_rejected_and_hooks_restored(self):
        original = torch.Tensor.normal_
        with self.assertRaisesRegex(ValueError, "Unrecorded"):
            with InitializationReplay().record():
                torch.rand(5)
        self.assertIs(torch.Tensor.normal_, original)

    def test_constructor_exception_restores_hooks(self):
        original = torch.randn
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with InitializationReplay().record():
                raise RuntimeError("failed")
        self.assertIs(torch.randn, original)

    def test_cache_preserves_rng_and_rejects_checkpoint_change(self):
        # Use a real function namespace, just like the upstream clone.
        def build_sam(checkpoint):
            return torch.nn.Linear(3, 4).eval()
        class SamPredictor:
            def __init__(self, model):
                self.model = model
        namespace = dict(build_sam=build_sam, SamPredictor=SamPredictor)
        exec('def run_sam(img_pil, sam_ckpt, boxes_filt, pred_phrases=None, device="cpu"):\n'
             '    predictor = SamPredictor(build_sam(checkpoint=sam_ckpt).to(device))\n'
             '    return predictor.model.training\n', namespace)
        original = namespace["run_sam"]
        cache = cached_sam(original, device="cpu")
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "model.pt"
            checkpoint.write_bytes(b"frozen")
            for seed in (3, 8, 11):
                torch.manual_seed(seed)
                original(None, checkpoint, None)
                expected = torch.get_rng_state()
                torch.manual_seed(seed)
                self.assertFalse(cache(None, checkpoint, None))
                self.assertTrue(torch.equal(torch.get_rng_state(), expected))
            self.assertEqual(cache.counters["model_loads"], 1)
            with self.assertRaisesRegex(ValueError, "one device"):
                cache(None, checkpoint, None, device="cuda")
            checkpoint.write_bytes(b"different checkpoint")
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                cache(None, checkpoint, None)
        cache.close()


class EmbeddingTests(unittest.TestCase):
    def test_pixels_format_and_inplace_changes_invalidate(self):
        calls = []
        predictor = SimpleNamespace(set_image=lambda image, **kw: calls.append((image.copy(), kw)))
        counts = dict(embedding_hits=0, image_encodes=0)
        cache = ImageEmbeddingCache(predictor, counts)
        image = np.zeros((4, 5, 3), np.uint8)
        cache.set_image(image)
        cache.set_image(image.copy())
        image[0, 0, 0] = 255
        cache.set_image(image)
        cache.set_image(image, "BGR")
        self.assertEqual(len(calls), 3)
        self.assertEqual(counts, dict(embedding_hits=1, image_encodes=3))

    def test_encoder_failure_invalidates_previous_image(self):
        calls = []
        def encode(image, **kwargs):
            calls.append(1)
            if image.any():
                raise RuntimeError("encoder failed")
        cache = ImageEmbeddingCache(SimpleNamespace(set_image=encode), dict(embedding_hits=0, image_encodes=0))
        image = np.zeros((2, 2, 3), np.uint8)
        cache.set_image(image)
        with self.assertRaises(RuntimeError):
            cache.set_image(image + 1)
        cache.set_image(image)
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()

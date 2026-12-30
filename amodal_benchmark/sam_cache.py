"""Opt-in SAM reuse for a single sequential worker; no weights or masks change.

This is an experimental adapter, not enabled in any frozen benchmark. SAM's
discarded random initialization still consumes CPU RNG on cache hits. Recording
and replaying those draws avoids silently changing later stochastic operations.
"""
from contextlib import contextmanager
from functools import wraps
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import types

import numpy as np


def load_rng_accelerator(validation_path):
    """Load only a source-bound, tested accelerator for the pinned Torch build."""
    import torch
    validation_path = Path(validation_path)
    validation = json.loads(validation_path.read_bytes())
    library = Path(validation["library"])
    source = Path(__file__).with_name("sam_rng_advance.cpp")
    checksum = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if (not str(torch.__version__).startswith("1.13.1") or not validation["verified"]
            or validation["tests"] < 161 or validation["torch"] != str(torch.__version__)
            or validation["library_sha256"] != checksum(library)
            or validation["source_sha256"] != checksum(source)):
        raise ValueError("Native RNG acceleration validation differs")
    spec = importlib.util.spec_from_file_location(library.stem, library)
    accelerator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accelerator)
    binding = dict(source_sha256=checksum(source), library_sha256=checksum(library),
                   validation_sha256=checksum(validation_path))
    return accelerator.advance_uniform_float32, binding


class InitializationReplay:
    """Record the CPU draws used by the pinned SAM constructor, then replay them.

    The temporary hooks require a single Python caller during construction.
    Only contiguous CPU draws using the default generator are supported. A
    full RNG-state comparison rejects constructors with unrecorded randomness.
    """

    def __init__(self, advance_uniform=None):
        import torch
        self.torch = torch
        self.draws = []
        self.advance_uniform = advance_uniform

    @contextmanager
    def record(self):
        torch = self.torch
        before = torch.get_rng_state().clone()
        originals = {name: getattr(torch.Tensor, name) for name in ("uniform_", "normal_")}
        original_randn = torch.randn

        def tensor_hook(name):
            original = originals[name]

            def draw(tensor, *args, **kwargs):
                if tensor.device.type != "cpu" or not tensor.is_contiguous() or kwargs.get("generator") is not None:
                    raise ValueError("SAM constructor requires contiguous default-generator CPU draws")
                self.draws.append((name, tuple(tensor.shape), tensor.dtype, args, dict(kwargs)))
                return original(tensor, *args, **kwargs)
            return draw

        def randn(*args, **kwargs):
            if (str(kwargs.get("device", "cpu")) != "cpu" or kwargs.get("generator") is not None
                    or kwargs.get("out") is not None):
                raise ValueError("SAM constructor requires default-generator CPU randn")
            self.draws.append(("randn", None, None, args, dict(kwargs)))
            return original_randn(*args, **kwargs)

        self.draws.clear()
        try:
            for name in originals:
                setattr(torch.Tensor, name, tensor_hook(name))
            torch.randn = randn
            yield
        finally:
            for name, original in originals.items():
                setattr(torch.Tensor, name, original)
            torch.randn = original_randn
        after = torch.get_rng_state().clone()
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(before)
            self.replay()
            if not torch.equal(torch.get_rng_state(), after):
                raise ValueError("Unrecorded SAM constructor randomness; cache refused")

    def replay(self):
        torch = self.torch
        with torch.no_grad():
            pending_uniform = 0
            for name, shape, dtype, args, kwargs in self.draws:
                if name == "uniform_" and dtype == torch.float32 and self.advance_uniform is not None:
                    pending_uniform += math.prod(shape)
                    continue
                if pending_uniform:
                    self.advance_uniform(pending_uniform)
                    pending_uniform = 0
                if name == "randn":
                    torch.randn(*args, **kwargs)
                else:
                    # Each discarded buffer is at most one parameter, not a
                    # second 2.5 GB model. Preserve shape and normal-tail rules.
                    tensor = torch.empty(shape, dtype=dtype, device="cpu")
                    getattr(tensor, name)(*args, **kwargs)
            if pending_uniform:
                self.advance_uniform(pending_uniform)


class ImageEmbeddingCache:
    def __init__(self, predictor, counters):
        self.predictor = predictor
        self.counters = counters
        self.image = None
        self.image_format = None

    def __getattr__(self, name):
        return getattr(self.predictor, name)

    def set_image(self, image, image_format="RGB"):
        if (self.image is not None and image_format == self.image_format
                and np.array_equal(image, self.image)):
            self.counters["embedding_hits"] += 1
            return
        # Invalidate first so a failed encoder call cannot leave a stale hit.
        self.image = None
        self.predictor.set_image(image, image_format=image_format)
        self.image = np.array(image, copy=True)
        self.image_format = image_format
        self.counters["image_encodes"] += 1


def cached_sam(original, *, device="cuda", advance_uniform=None):
    """Clone the original run_sam with cached factories; keep its body unchanged.

    Bind to one checkpoint and device. A changed checkpoint, unexpected model,
    or RNG implementation fails closed. Call close() before loading metrics.
    """
    signature = inspect.signature(original)
    build = original.__globals__["build_sam"]
    predictor_type = original.__globals__["SamPredictor"]
    replay = InitializationReplay(advance_uniform=advance_uniform)
    state = {"model": None, "predictor": None, "checkpoint": None}
    counters = dict(calls=0, model_loads=0, initialization_replays=0,
                    image_encodes=0, embedding_hits=0)

    def checkpoint_identity(checkpoint):
        path = Path(checkpoint).resolve(strict=True)
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ino

    def build_cached(*, checkpoint):
        identity = checkpoint_identity(checkpoint)
        if state["checkpoint"] is not None and identity != state["checkpoint"]:
            raise ValueError("SAM checkpoint changed during cache lifetime")
        if state["model"] is None:
            with replay.record():
                model = build(checkpoint=checkpoint)
            if model.training:
                raise ValueError("SAM cache is inference-only")
            state.update(model=model, checkpoint=identity)
            counters["model_loads"] += 1
        else:
            replay.replay()
            counters["initialization_replays"] += 1
        return state["model"]

    def predictor_cached(model):
        if model is not state["model"]:
            raise ValueError("Unexpected SAM model")
        if state["predictor"] is None:
            state["predictor"] = ImageEmbeddingCache(predictor_type(model), counters)
        return state["predictor"]

    namespace = dict(original.__globals__, build_sam=build_cached, SamPredictor=predictor_cached)
    implementation = types.FunctionType(original.__code__, namespace, original.__name__,
                                        original.__defaults__, original.__closure__)
    implementation.__kwdefaults__ = original.__kwdefaults__

    @wraps(original)
    def run(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if str(bound.arguments["device"]) != str(device):
            raise ValueError("SAM cache is bound to one device")
        counters["calls"] += 1
        return implementation(*args, **kwargs)

    def close():
        state.update(model=None, predictor=None, checkpoint=None)
        replay.draws.clear()

    run.counters = counters
    run.close = close
    return run

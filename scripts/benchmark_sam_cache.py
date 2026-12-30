#!/usr/bin/env python3
"""Measure original versus cached SAM on one GPU, without training or scoring.

Each arm runs in a fresh process with the full frozen PD-MC models resident.
The same predeclared image/box sequence, CPU/CUDA RNG states and masks are
compared exactly. This is a component experiment, not a full benchmark claim.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from amodal_benchmark.inference import SD_MODEL, UPSTREAM_MAIN_SHA256, load_upstream
from amodal_benchmark.sam_cache import cached_sam, load_rng_accelerator


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def run_arm(args):
    import os
    import torch
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or "QUADRO RTX 6000" not in torch.cuda.get_device_name().upper()
            or not str(torch.__version__).startswith("1.13.1") or torch.version.cuda != "11.7"):
        raise RuntimeError("This pilot requires one Quadro RTX 6000 and pinned Torch/CUDA")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261126)
    os.chdir(args.repo)
    upstream = load_upstream(args.repo, SD_MODEL, boundary_check="released")
    start = time.perf_counter()
    models = upstream.load_models(
        str(args.repo / "Grounded-Segment-Anything/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"),
        str(args.repo / "Grounded-Segment-Anything/groundingdino_swint_ogc.pth"),
        str(args.repo / "InstaOrder/InstaOrder_ckpt/InstaOrder_InstaOrderNet_od.pth.tar"),
        str(args.repo / "lama/big-lama/config.yaml"),
        str(args.repo / "lama/big-lama/models/best.ckpt"), 35)
    torch.cuda.synchronize()
    model_startup_seconds = time.perf_counter() - start
    checkpoint = args.repo / "Grounded-Segment-Anything/sam_vit_h_4b8939.pth"
    phases = {"build_load": [], "encode": [], "decode": []}

    def timed(key, function, *values, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = function(*values, **kwargs)
        torch.cuda.synchronize()
        phases[key].append(time.perf_counter() - start)
        return result

    class TimedPredictor:
        def __init__(self, model):
            self.predictor = upstream.SamPredictor(model)
        def __getattr__(self, name):
            return getattr(self.predictor, name)
        def set_image(self, *values, **kwargs):
            return timed("encode", self.predictor.set_image, *values, **kwargs)
        def predict_torch(self, *values, **kwargs):
            return timed("decode", self.predictor.predict_torch, *values, **kwargs)

    namespace = dict(upstream.run_sam.__globals__, SamPredictor=TimedPredictor,
        build_sam=lambda **kw: timed("build_load", upstream.build_sam, **kw))
    original = types.FunctionType(upstream.run_sam.__code__, namespace,
        upstream.run_sam.__name__, upstream.run_sam.__defaults__)
    advance_uniform, rng_binding = (None, None)
    if args.rng_validation:
        if args.arm != "cached":
            raise ValueError("Native RNG advance requires the cached arm")
        advance_uniform, rng_binding = load_rng_accelerator(args.rng_validation)
    runner = original if args.arm == "original" else cached_sam(original, advance_uniform=advance_uniform)
    # Three ordinary input images, two detector box queries each, then an
    # evicted image and an empty detection. No benchmark labels or tuning.
    paths = [args.input / name for name in (
        "1.jpg", "COCO_val2014_000000000139.jpg", "COCO_val2014_000000001532.jpg")]
    images = [Image.open(path).convert("RGB") for path in paths]
    sequence = [(index, count) for index in range(3) for count in (1, 3)] + [(0, 2), (2, 0)]
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for i, (image_index, count) in enumerate(sequence):
        torch.manual_seed(20261126 + i)
        boxes = torch.tensor([[.5, .5, .55, .55], [.3, .4, .25, .35], [.7, .6, .3, .4]],
                             dtype=torch.float32)[:count].clone()
        torch.cuda.synchronize()
        start = time.perf_counter()
        rgb, masks = runner(images[image_index].copy(), str(checkpoint), boxes)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        row = dict(call=i, image=paths[image_index].name, boxes=count, seconds=elapsed,
            masks_shape=None if masks is None else list(masks.shape),
            masks_sha256=None if masks is None else digest(masks.tobytes()),
            rgb_sha256=None if rgb is None else digest(rgb.tobytes()),
            mutated_boxes_sha256=digest(boxes.numpy().tobytes()),
            cpu_rng_sha256=digest(torch.get_rng_state().numpy().tobytes()),
            cuda_rng_sha256=digest(torch.cuda.get_rng_state().cpu().numpy().tobytes()))
        rows.append(row)
        print(json.dumps(dict(arm=args.arm, **row)), flush=True)
    result = dict(at=datetime.now(timezone.utc).isoformat(), arm=args.arm,
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        upstream_main_sha256=UPSTREAM_MAIN_SHA256,
        checkpoint_sha256=digest(checkpoint.read_bytes()),
        inputs={path.name: digest(path.read_bytes()) for path in paths},
        full_pipeline_models_resident=True, training_performed=False,
        model_startup_seconds=model_startup_seconds, rows=rows, phases=phases,
        total_seconds=sum(row["seconds"] for row in rows),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        counters=getattr(runner, "counters", None), rng_accelerator=rng_binding, benchmark_success=False)
    write(args.output / (args.arm + ".json"), result)
    if args.arm == "cached":
        runner.close()
    del models, runner, upstream
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("original", "cached"))
    parser.add_argument("--rng-validation", type=Path)
    args = parser.parse_args()
    args.repo, args.input, args.output = (path.resolve() for path in (args.repo, args.input, args.output))
    if args.arm:
        run_arm(args)
        return
    if args.rng_validation:
        parser.error("Use --arm cached to compare accelerated results with the saved original arm")
    args.output.mkdir(parents=True, exist_ok=False)
    for arm in ("original", "cached"):
        with (args.output / (arm + ".log")).open("x", encoding="utf8") as log:
            subprocess.run([sys.executable, __file__, "--repo", str(args.repo), "--input", str(args.input),
                "--output", str(args.output), "--arm", arm], stdout=log, stderr=subprocess.STDOUT, check=True)
    original, cached = [json.loads((args.output / (arm + ".json")).read_bytes()) for arm in ("original", "cached")]
    keys = ("call", "image", "boxes", "masks_shape", "masks_sha256", "rgb_sha256", "mutated_boxes_sha256",
            "cpu_rng_sha256", "cuda_rng_sha256")
    differences = [{"call": i, "keys": [key for key in keys if before[key] != after[key]]}
                   for i, (before, after) in enumerate(zip(original["rows"], cached["rows"]))]
    differences = [row for row in differences if row["keys"]]
    verified = len(original["rows"]) == len(cached["rows"]) == 8 and not differences
    verified = verified and original["inputs"] == cached["inputs"] and original["checkpoint_sha256"] == cached["checkpoint_sha256"]
    # Nonempty detections must actually return masks; matching failures cannot
    # be counted as successful GPU validation.
    verified = verified and all(row["masks_shape"] and row["masks_shape"][0] == row["boxes"]
        for row in original["rows"] if row["boxes"])
    result = dict(verified=bool(verified), differences=differences, calls=8,
        original_seconds=original["total_seconds"], cached_seconds=cached["total_seconds"],
        speedup=original["total_seconds"] / cached["total_seconds"],
        counters=cached["counters"], peak_allocated_bytes=cached["peak_allocated_bytes"],
        scope="SAM segmentation only, full PD-MC models resident; not end-to-end diffusion or a benchmark ETA",
        no_training=True, benchmark_success=False,
        sources={str(path.relative_to(ROOT)): digest(path.read_bytes()) for path in (
            Path(__file__).resolve(), ROOT / "amodal_benchmark/sam_cache.py", ROOT / "amodal_benchmark/inference.py")})
    write(args.output / "comparison.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not verified:
        raise RuntimeError("SAM cache validation failed; preserve both arms")


if __name__ == "__main__":
    main()

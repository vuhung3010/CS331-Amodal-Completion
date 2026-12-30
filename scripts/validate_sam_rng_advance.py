#!/usr/bin/env python3
"""Compile and verify exact CPU RNG skipping; no neural model or training."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.cpp_extension import load


def load_accelerator(source, build):
    if not str(torch.__version__).startswith("1.13.1"):
        raise RuntimeError("The RNG accelerator is validated only for PyTorch 1.13.1")
    source = Path(source).resolve()
    build = Path(build).resolve()
    build.mkdir(parents=True, exist_ok=True)
    name = "sam_rng_advance_" + hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    module = load(name=name, sources=[str(source)], build_directory=str(build),
                  extra_cflags=["-O3"], with_cuda=False, verbose=False)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    module = load_accelerator(args.source, args.build)
    torch.set_num_threads(2)
    rows = []
    for seed in (0, 1, 12345, 2147483647):
        for offset in (0, 1, 623, 624, 625):
            for count in (0, 1, 2, 623, 624, 625, 1248, 100003):
                torch.manual_seed(seed)
                torch.randn(1)  # Preserve the normal-distribution cache too.
                torch.empty(offset).uniform_()
                before = torch.get_rng_state()
                torch.empty(count).uniform_(-.1, .2)
                expected = torch.get_rng_state()
                torch.set_rng_state(before)
                module.advance_uniform_float32(count)
                if not torch.equal(expected, torch.get_rng_state()):
                    raise RuntimeError(f"RNG mismatch: {seed}, {offset}, {count}")
                rows.append(dict(seed=seed, offset=offset, count=count, exact=True))
    count = 64000000
    timings = {}
    for mode in ("tensor", "advance"):
        torch.manual_seed(20261126)
        start = time.perf_counter()
        if mode == "tensor":
            torch.empty(count).uniform_()
            expected = torch.get_rng_state()
        else:
            module.advance_uniform_float32(count)
            if not torch.equal(torch.get_rng_state(), expected):
                raise RuntimeError("Large RNG mismatch")
        timings[mode] = time.perf_counter() - start
    result = dict(verified=True, tests=len(rows)+1, rows=rows, timings=timings,
        source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        library=str(module.__file__), library_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
        torch=str(torch.__version__), training=False)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()

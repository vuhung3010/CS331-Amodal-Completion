#!/usr/bin/env python3
"""Run a separate serial inference experiment against an unchanged source freeze.

Requires fresh outputs and binds the acceleration adapter into run_config.json.
Never trains, changes admission checks, resumes an old run, or registers results.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--frozen-source", type=Path, required=True)
    parser.add_argument("--sam-cache-mode", choices=("original", "cached"), required=True)
    parser.add_argument("--rng-validation", type=Path,
                        help="Optional verified native RNG-advance receipt")
    options, evaluator_arguments = parser.parse_known_args()
    source = options.frozen_source.resolve(strict=True)
    manifest_path = source.parent / (source.name + "-manifest.json")
    manifest = json.loads(manifest_path.read_bytes())
    for name, expected in manifest["files"].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source) or sha256(path) != expected:
            raise ValueError("Frozen source differs: " + name)
    # Load the new adapter without adding files to the frozen package.
    adapter_path = Path(__file__).resolve().parents[1] / "amodal_benchmark/sam_cache.py"
    spec = importlib.util.spec_from_file_location("experimental_sam_cache", adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    sys.path.insert(0, str(source))
    import evaluate_open_world as evaluator
    import torch
    advance_uniform = None
    accelerator_binding = None
    if options.rng_validation:
        if options.sam_cache_mode != "cached":
            raise ValueError("RNG acceleration requires the cached arm")
        advance_uniform, accelerator_binding = adapter.load_rng_accelerator(options.rng_validation)
    args = evaluator.parse_args(evaluator_arguments)
    if (args.workers != "1" or args.worker_index is not None or not args.inference_only
            or args.score_only or args.check_only or args.reuse_results_from or args.config):
        raise ValueError("Speed experiments require one worker, inference-only, and fresh outputs")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Allocate exactly one GPU")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError("Preserve prior runs; choose a new output directory")
    output.mkdir(parents=True)
    contract = dict(schema=1, mode=options.sam_cache_mode, frozen_manifest_sha256=sha256(manifest_path),
        adapter_sha256=sha256(adapter_path), launcher_sha256=sha256(__file__),
        rng_accelerator=accelerator_binding,
        workers=1, training=False, experimental=True, benchmark_admitted=False,
        scope="Separate exact-output inference timing; not a registered full benchmark")
    (output / "acceleration-contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    original_loader, original_config = evaluator.load_upstream, evaluator.ensure_run_config
    caches = []

    def load(*values, **kwargs):
        upstream = original_loader(*values, **kwargs)
        if options.sam_cache_mode == "cached":
            upstream.run_sam = adapter.cached_sam(upstream.run_sam, advance_uniform=advance_uniform)
            caches.append(upstream.run_sam)
        return upstream

    def configure(path, config):
        if Path(path).name == "run_config.json":
            config = dict(config, experimental_acceleration=contract)
        return original_config(path, config)

    evaluator.load_upstream, evaluator.ensure_run_config = load, configure
    torch.cuda.reset_peak_memory_stats()
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    succeeded = False
    try:
        code = evaluator.main(evaluator_arguments)
        torch.cuda.synchronize()
        succeeded = code in (None, 0)
        return code
    finally:
        receipt = dict(started=started, finished=datetime.now(timezone.utc).isoformat(),
            seconds=time.perf_counter() - start, succeeded=succeeded,
            gpu=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            caches=[dict(cache.counters) for cache in caches], training=False,
            contract_sha256=sha256(output / "acceleration-contract.json"))
        (output / "acceleration-timing.json").write_text(json.dumps(receipt, indent=2) + "\n")
        for cache in caches:
            cache.close()


if __name__ == "__main__":
    raise SystemExit(main())

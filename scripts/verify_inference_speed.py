#!/usr/bin/env python3
"""Independently verify saved speed experiments; never execute models."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def artifacts(folder):
    return {path.relative_to(folder).as_posix(): digest(path)
            for path in sorted(folder.rglob("*")) if path.is_file()}


def verify(study, fast=False):
    component = study / "gpu-comparison-cachefix"
    component_before = component / "original.json"
    component_after = (study / "gpu-comparison-fast" if fast else component) / "cached.json"
    before, after = read(component_before), read(component_after)
    required = ("call", "image", "boxes", "masks_shape", "masks_sha256", "rgb_sha256",
                "mutated_boxes_sha256", "cpu_rng_sha256", "cuda_rng_sha256")
    if len(before["rows"]) != 8 or len(after["rows"]) != 8:
        raise ValueError("Missing component cases")
    for original, cached in zip(before["rows"], after["rows"]):
        if any(original[key] != cached[key] for key in required):
            raise ValueError("Component output or RNG mismatch")
        if original["boxes"] and (not original["masks_shape"] or original["masks_shape"][0] != original["boxes"]):
            raise ValueError("Component detections failed")
    for key in ("checkpoint_sha256", "inputs", "upstream_main_sha256", "gpu", "torch", "cuda"):
        if before[key] != after[key]:
            raise ValueError("Component execution identity differs: " + key)
    if after["counters"]["model_loads"] != 1 or after["counters"]["initialization_replays"] != 7:
        raise ValueError("The model cache did not execute")
    original = study / "end-to-end-original"
    cached = study / ("end-to-end-fast" if fast else "end-to-end-cached")
    configs = [read(path / "run_config.json") for path in (original, cached)]
    contracts = [config.pop("experimental_acceleration") for config in configs]
    if configs[0] != configs[1]:
        raise ValueError("Scientific inference configuration differs")
    if [contract["mode"] for contract in contracts] != ["original", "cached"]:
        raise ValueError("Wrong execution arms")
    for contract in contracts:
        if contract["training"] is not False or contract["workers"] != 1:
            raise ValueError("Not a training-free one-GPU experiment")
    if contracts[0]["frozen_manifest_sha256"] != contracts[1]["frozen_manifest_sha256"]:
        raise ValueError("Source freeze differs")
    for folder, contract in zip((original, cached), contracts):
        if read(folder / "acceleration-contract.json") != contract:
            raise ValueError("Acceleration contract is not bound to run configuration")
        if read(folder / "acceleration-timing.json")["contract_sha256"] != digest(folder / "acceleration-contract.json"):
            raise ValueError("Timing contract binding differs")
    if fast:
        validation = read(study / "rng-validation.json")
        acceleration = contracts[1]["rng_accelerator"]
        if (not validation["verified"] or validation["tests"] < 161
                or acceleration["validation_sha256"] != digest(study / "rng-validation.json")
                or acceleration["library_sha256"] != validation["library_sha256"]
                or acceleration["source_sha256"] != validation["source_sha256"]
                or after["rng_accelerator"] != acceleration):
            raise ValueError("Fast RNG proof is not bound to both execution scopes")
    inventories = [artifacts(path / "targets") for path in (original, cached)]
    if not inventories[0] or inventories[0] != inventories[1]:
        names = set(inventories[0]) | set(inventories[1])
        differences = [name for name in sorted(names) if inventories[0].get(name) != inventories[1].get(name)]
        raise ValueError("End-to-end artifacts differ: " + repr(differences))
    records = [read(path) for path in sorted((original / "targets").glob("**/result.json"))]
    expected = read(study / "timing-targets.json")["target_ids"]
    if [record["id"] for record in records] != expected or any(record["status"] != "success" for record in records):
        raise ValueError("Expected completed timing targets are missing")
    decisions = list((original / "targets").glob("**/decision.json"))
    if not decisions:
        raise ValueError("No full candidate pool was executed")
    for path in decisions:
        decision = read(path)
        if len(decision["seeds"]) != 8 or len(list(path.parent.glob("candidate-*.png"))) != 8:
            raise ValueError("The eight-candidate policy changed")
    timings = [read(path / "acceleration-timing.json") for path in (original, cached)]
    if not all(timing["succeeded"] and timing["training"] is False for timing in timings):
        raise ValueError("An inference arm failed")
    component_times = [sum(row["seconds"] for row in arm["rows"]) for arm in (before, after)]
    return dict(verified=True, no_training=True, gpu=after["gpu"], gpus=1,
        component=dict(calls=8, original_seconds=component_times[0], cached_seconds=component_times[1],
            speedup=component_times[0] / component_times[1], exact_masks_and_rng=True),
        end_to_end=dict(targets=expected, iterations=len(decisions), candidates=8*len(decisions),
            identical_artifacts=len(inventories[0]), original_seconds=timings[0]["seconds"],
            cached_seconds=timings[1]["seconds"], speedup=timings[0]["seconds"] / timings[1]["seconds"],
            percent_time_saved=100*(1-timings[1]["seconds"] / timings[0]["seconds"]),
            peak_allocated_bytes=timings[1]["peak_allocated_bytes"], caches=timings[1]["caches"]),
        limitations=["One predeclared timing target, one trial per arm; no full-benchmark ETA",
            "The original arm ran first; startup and filesystem-cache variation are included",
            "Quality metrics were not recomputed; all saved candidate and completion artifacts match",
            "No evidence yet that one optimized GPU replaces four GPUs or meets a sub-day full run"],
        receipts={str(path.relative_to(study)): digest(path) for path in (
            component_before, component_after, original / "acceleration-timing.json",
            cached / "acceleration-timing.json", study / "timing-targets.json")},
        target_artifact_hashes=inventories[0], benchmark_success=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    result = verify(args.study, fast=args.fast)
    name = "independent-verification-fast.json" if args.fast else "independent-verification.json"
    with (args.study / name).open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "target_artifact_hashes"}, indent=2))


if __name__ == "__main__":
    main()

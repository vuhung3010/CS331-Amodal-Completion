"""Verify the byte counts and SHA-256 hashes of published research evidence."""
import argparse
import hashlib
import json
from pathlib import Path


def verify_shape_aware(root, manifest):
    """Check the single study package and its bindings to the published tables."""
    package = root / "releases" / "shape-aware"
    current = package / "current.json"
    if (manifest.get("current_release") != current.relative_to(root).as_posix()
            or hashlib.sha256(current.read_bytes()).hexdigest() != manifest.get("current_release_sha256")):
        raise SystemExit("Unexpected Shape-Aware manifest")
    study = json.loads(current.read_bytes())
    if study["method"] != "Shape-Aware" or study["selected_step"] != 1200:
        raise SystemExit("Unexpected Shape-Aware method or fit")
    evidence = {row["path"]: row["sha256"] for row in manifest["files"]
                if row["path"].startswith("output/shape-aware/")}
    if not evidence or evidence != study["evidence"]:
        raise SystemExit("Shape-Aware evidence differs from the published inventory")
    source = package / "source"
    files = {p.relative_to(root).as_posix(): p for p in source.iterdir() if p.is_file()}
    if not files or set(files) != set(study["source"]):
        raise SystemExit("Unexpected Shape-Aware source inventory")
    for name, path in files.items():
        if (not path.resolve().is_relative_to(source)
                or hashlib.sha256(path.read_bytes()).hexdigest() != study["source"][name]):
            raise SystemExit(f"Shape-Aware file differs: {name}")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "results/published-files.json").read_bytes())
    if manifest.get("schema") != 1 or not manifest.get("files"):
        raise SystemExit("Invalid or empty published-results manifest")
    seen = set()
    total = 0
    for row in manifest["files"]:
        relative = row["path"]
        path = (root / relative).resolve()
        if not path.is_relative_to(root / "output") or relative in seen:
            raise SystemExit(f"Unsafe or duplicate evidence path: {relative}")
        seen.add(relative)
        if not path.is_file():
            raise SystemExit(f"Missing published evidence: {relative}")
        data = path.read_bytes()
        if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise SystemExit(f"Published evidence does not match its manifest: {relative}")
        total += len(data)
    count = verify_shape_aware(root, manifest)
    print(f"Verified {count} Shape-Aware source and parameter files.")
    print(f"Verified {len(seen)} published result files ({total:,} bytes).")
    print("Scope: file integrity only; no new inference or benchmark success claim.")


if __name__ == "__main__":
    main()

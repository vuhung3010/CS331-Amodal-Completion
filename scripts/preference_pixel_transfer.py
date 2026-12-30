"""Transfer frozen reviewer bytes using verified prior images and lossless pixel patches.

Transport only: every restored WebP must equal the existing frozen SHA-256.
Pillow/libwebp versions are bound; old packets and study manifests are never edited.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import zlib

from PIL import Image, features


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def safe(root, name):
    path = (Path(root) / name).resolve()
    if Path(root).resolve() not in path.parents:
        raise ValueError("Unsafe image path")
    return path


def checked_image(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("Image bytes differ: " + str(path))
    return Image.open(io.BytesIO(data)).convert("RGBA")


def predictor(old, row):
    image = checked_image(safe(old / "dist", row["base_file"]), row["base_sha256"])
    if row["scene"]:
        return image
    left, top, right, bottom = row["bounds"]
    frame = Image.new("RGBA", (right-left, bottom-top), (0, 0, 0, 0))
    row_offset, col_offset = row["base_offset"]
    frame.paste(image, (col_offset-left, row_offset-top))
    return frame


def xor(a, b):
    if len(a) != len(b):
        raise ValueError("Pixel sizes differ")
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")


def encode(image):
    stream = io.BytesIO()
    image.save(stream, "WEBP", lossless=True, method=4, exact=True)
    return stream.getvalue()


def package(packet, old, destination, limit=None, workers=4):
    packet, old, destination = map(Path, (packet, old, destination))
    if destination.exists():
        raise ValueError("Use a fresh transfer destination")
    study, previous = read(packet / "dist/study.json"), read(old / "dist/study.json")
    keys = read(packet / "COORDINATOR_ONLY/key.json")
    old_keys = read(old / "COORDINATOR_ONLY/key.json")
    assert keys["study_id"] == study["study_id"] and old_keys["study_id"] == previous["study_id"]
    by_target = {r["target_id"]: r for r in old_keys["cases"]}
    old_cases = {c["id"]: c for c in previous["cases"]}
    keys_by_id = {r["case_id"]: r for r in keys["cases"]}
    rows = []
    for case in study["cases"][:limit]:
        key = keys_by_id[case["id"]]
        prior = by_target[key["target_id"]]
        prior_case = old_cases[prior["case_id"]]
        method_slots = {m: s for s, m in prior["assignment"].items()}
        for name, filename in case["files"].items():
            if name in ("context", "scene"):
                base_name, offset = "scene", [0, 0]
            else:
                base_name = "visible" if name == "visible" else method_slots.get(key["assignment"][name], previous["slots"][0])
                left, top, _, _ = prior["bounds_xyxy"]
                offset = [top, left]
            rows.append({"file": filename, "sha256": key["display_sha256"][name],
                         "base_file": prior_case["files"][base_name], "base_sha256": prior["display_sha256"][base_name],
                         "base_offset": offset, "bounds": key["bounds_xyxy"], "scene": name == "scene"})

    def prepare(row):
        raw = safe(packet / "dist", row["file"]).read_bytes()
        if sha(raw) != row["sha256"]:
            raise ValueError("Frozen target differs")
        target = Image.open(io.BytesIO(raw)).convert("RGBA")
        predicted = predictor(old, row)
        if target.size != predicted.size:
            raise ValueError("Prediction dimensions differ")
        patch = zlib.compress(xor(target.tobytes(), predicted.tobytes()), 6)
        # Encoder replay must already be exact before sending any pixel patch.
        use_patch = len(patch) < len(raw) and sha(encode(target)) == row["sha256"]
        payload = patch if use_patch else raw
        row = {**row, "kind": "xor-rgba-zlib" if use_patch else "webp",
               "size": list(target.size), "payload_sha256": sha(payload)}
        return row, payload

    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "study_id": study["study_id"], "base_study_id": previous["study_id"],
                "pillow": Image.__version__, "webp": features.version("webp"), "files": []}
    with ThreadPoolExecutor(max_workers=workers) as pool, zipfile.ZipFile(destination, "x", zipfile.ZIP_STORED) as archive:
        for index, (row, payload) in enumerate(pool.map(prepare, rows)):
            row["payload"] = f"payload/{index:05d}"
            archive.writestr(row["payload"], payload)
            manifest["files"].append(row)
            if (index+1) % 600 == 0:
                print(json.dumps({"prepared": index+1, "of": len(rows)}), flush=True)
        archive.writestr("manifest.json", json.dumps(manifest))
    receipt = {"status": "ready", "study_id": study["study_id"], "files": len(rows),
               "archive": str(destination), "bytes": destination.stat().st_size,
               "sha256": sha(destination.read_bytes()), "pixel_patches": sum(r["kind"] != "webp" for r in manifest["files"])}
    destination.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    return receipt


def restore(packet, old, archive_path, destination, workers=4):
    packet, old, archive_path, destination = map(Path, (packet, old, archive_path, destination))
    receipt = read(archive_path.with_suffix(".json"))
    if sha(archive_path.read_bytes()) != receipt["sha256"]:
        raise ValueError("Transfer archive differs")
    study = read(packet / "dist/study.json")
    key = read(packet / "COORDINATOR_ONLY/key.json")
    keys = {r["case_id"]: r for r in key["cases"]}
    expected = {c["files"][name]: digest for c in study["cases"] for name, digest in keys[c["id"]]["display_sha256"].items()}
    archive = zipfile.ZipFile(archive_path)
    manifest = json.loads(archive.read("manifest.json"))
    if manifest["study_id"] != study["study_id"] or manifest["base_study_id"] != read(old / "dist/study.json")["study_id"]:
        raise ValueError("Wrong transfer round")
    if manifest["pillow"] != Image.__version__ or manifest["webp"] != features.version("webp"):
        raise ValueError("Use the frozen transfer encoder versions")
    rows = manifest["files"]
    if len({r["file"] for r in rows}) != len(rows) or any(expected.get(r["file"]) != r["sha256"] for r in rows):
        raise ValueError("Transfer images differ from frozen inventory")
    if set(archive.namelist()) != {"manifest.json"} | {r["payload"] for r in rows}:
        raise ValueError("Unexpected transfer contents")

    def apply(row):
        path = safe(destination, row["file"])
        if path.exists():
            if sha(path.read_bytes()) != row["sha256"]:
                raise ValueError("Existing reviewer image differs")
            return
        payload = archive.read(row["payload"])
        if sha(payload) != row["payload_sha256"]:
            raise ValueError("Transfer payload differs")
        if row["kind"] == "xor-rgba-zlib":
            predicted = predictor(old, row)
            raw = xor(predicted.tobytes(), zlib.decompress(payload))
            payload = encode(Image.frombytes("RGBA", tuple(row["size"]), raw))
        elif row["kind"] != "webp":
            raise ValueError("Unknown transfer format")
        if sha(payload) != row["sha256"]:
            raise ValueError("Restored image differs from frozen bytes")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(apply, rows)):
            if (index+1) % 600 == 0:
                print(json.dumps({"verified_restored": index+1, "of": len(rows)}), flush=True)
    archive.close()
    print(json.dumps({"status": "passed", "images": len(rows), "all_frozen_hashes_verified": True}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("package", "restore"))
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "package":
        package(args.packet, args.base, args.archive, args.limit, args.workers)
    else:
        restore(args.packet, args.base, args.archive, args.destination or args.packet / "dist", args.workers)

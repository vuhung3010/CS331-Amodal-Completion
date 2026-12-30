"""Package only requested, hash-bound reviewer images for a new local round."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package(packet, request):
    packet = Path(packet).resolve()
    study = json.loads((packet / "dist/study.json").read_bytes())
    key = json.loads((packet / "COORDINATOR_ONLY/key.json").read_bytes())
    mappings = {row["case_id"]: row for row in key["cases"]}
    allowed = {case["files"][name]: sha for case in study["cases"]
               for name, sha in mappings[case["id"]]["display_sha256"].items()}
    if request["study_id"] != study["study_id"] or key["study_id"] != study["study_id"]:
        raise ValueError("Wrong study for transfer")
    files = request["files"]
    if any(name not in allowed or allowed[name] != sha for name, sha in files.items()):
        raise ValueError("Unrecognized or changed image in transfer request")
    request_hash = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    folder = packet / "transfers" / request_hash[:20]
    folder.mkdir(parents=True, exist_ok=True)
    archive, receipt = folder / "images.zip", folder / "archive.json"
    if receipt.exists():
        result = json.loads(receipt.read_bytes())
        if result["request_sha256"] != request_hash or file_hash(archive) != result["sha256"]:
            raise ValueError("Saved transfer differs")
        return result
    if archive.exists():
        raise ValueError("Unfinished transfer archive exists; preserve and reconcile it")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zipped:
        for name, sha in sorted(files.items()):
            path = (packet / "dist" / name).resolve()
            if (packet / "dist").resolve() not in path.parents or file_hash(path) != sha:
                raise ValueError("Unsafe or changed reviewer image")
            zipped.write(path, name)
    result = {"study_id": study["study_id"], "request_sha256": request_hash,
              "archive": str(archive), "files": len(files), "bytes": archive.stat().st_size,
              "sha256": file_hash(archive)}
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.packet_dir, json.load(sys.stdin))))

"""Resume a single hash-bound archive in disjoint SSH ranges (no study changes)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def download(receipt_path, destination, host, workers=8):
    receipt_path, destination = Path(receipt_path), Path(destination)
    receipt = json.loads(receipt_path.read_bytes())
    size = receipt["bytes"]
    chunk_size = 4 * 1024 * 1024
    parts = destination.with_suffix(destination.suffix + ".parts")
    parts.mkdir(exist_ok=True)
    def get(index):
        offset = index * chunk_size
        length = min(chunk_size, size-offset)
        part = parts / f"{index:05d}"
        if part.exists():
            if part.stat().st_size != length:
                raise ValueError("Existing range has wrong length; preserve and reconcile")
            return index
        command = ("dd if=" + shlex.quote(receipt["archive"]) + " iflag=skip_bytes,count_bytes bs=1048576 skip="
                   + str(offset) + " count=" + str(length) + " status=none")
        result = subprocess.run(["ssh", "-oBatchMode=yes", "-oConnectTimeout=15", host, command],
                                stdout=subprocess.PIPE, check=True, timeout=300)
        if len(result.stdout) != length:
            raise ValueError("Downloaded range has wrong length")
        part.write_bytes(result.stdout)
        print(json.dumps({"range": index, "bytes": length}), flush=True)
        return index
    count = (size + chunk_size-1) // chunk_size
    if not destination.exists():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(get, range(count)))
        pending = destination.with_suffix(destination.suffix + ".assembled")
        with pending.open("wb") as target:
            for index in range(count):
                target.write((parts / f"{index:05d}").read_bytes())
        if pending.stat().st_size != size or hashlib.sha256(pending.read_bytes()).hexdigest() != receipt["sha256"]:
            raise ValueError("Assembled archive differs from frozen SHA-256")
        pending.replace(destination)
    if hashlib.sha256(destination.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("Saved archive differs")
    print(json.dumps({"status": "verified", "bytes": size, "sha256": receipt["sha256"], "ranges": count}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--host", default="daoqm@slurm.csse.rose-hulman.edu")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    download(args.receipt, args.destination, args.host, args.workers)

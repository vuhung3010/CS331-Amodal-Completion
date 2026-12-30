"""Recover a new frozen review round, reusing only identical local image bytes."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.package_preference_delta import file_hash
from scripts.validate_preference_study import validate

METADATA = {"dist/" + name for name in
            ("index.html", "style.css", "core.js", "app.js", "study.json", "study.js", "integrity.js")}
METADATA |= {"COORDINATOR_ONLY/key.json", "COORDINATOR_ONLY/build.json", "validation.json"}


def recover(packet, remote_packet, reuse_packets, host, transport="ssh-stream"):
    packet = Path(packet).resolve()
    packet.mkdir(parents=True, exist_ok=True)
    status_path = packet / "local-recovery.json"

    def status(phase, **values):
        data = {"phase": phase, **values}
        status_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(data), flush=True)

    def ssh(command, data=None):
        return subprocess.run(["ssh", "-oBatchMode=yes", "-oConnectTimeout=15", host, command],
                              input=data, stdout=subprocess.PIPE, check=True).stdout

    try:
        status("metadata")
        command = "tar -C " + shlex.quote(remote_packet) + " -cf - " + " ".join(map(shlex.quote, sorted(METADATA)))
        metadata = ssh(command)
        with tarfile.open(fileobj=io.BytesIO(metadata)) as source:
            members = source.getmembers()
            if {m.name for m in members} != METADATA or any(not m.isfile() for m in members):
                raise ValueError("Unexpected reviewer metadata archive")
            for member in members:
                path, content = packet / member.name, source.extractfile(member).read()
                if path.exists() and path.read_bytes() != content:
                    raise ValueError("Existing frozen packet metadata differs: " + member.name)
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(content)
        study = json.loads((packet / "dist/study.json").read_bytes())
        key = json.loads((packet / "COORDINATOR_ONLY/key.json").read_bytes())
        build = json.loads((packet / "COORDINATOR_ONLY/build.json").read_bytes())
        if file_hash(packet / "dist/study.json") != build["study_sha256"] or key["study_id"] != study["study_id"]:
            raise ValueError("Frozen study identity differs")
        mappings = {row["case_id"]: row for row in key["cases"]}
        needed = {case["files"][name]: sha for case in study["cases"]
                  for name, sha in mappings[case["id"]]["display_sha256"].items()}
        sources = {}
        for previous in reuse_packets:
            previous = Path(previous)
            old_study = json.loads((previous / "dist/study.json").read_bytes())
            old_key = json.loads((previous / "COORDINATOR_ONLY/key.json").read_bytes())
            old_rows = {row["case_id"]: row for row in old_key["cases"]}
            for case in old_study["cases"]:
                for name, sha in old_rows[case["id"]]["display_sha256"].items():
                    sources.setdefault(sha, previous / "dist" / case["files"][name])
        reused, present, verified, missing = 0, 0, set(), {}
        status("reusing_images", images=len(needed))
        for name, sha in needed.items():
            target = (packet / "dist" / name).resolve()
            if (packet / "dist").resolve() not in target.parents:
                raise ValueError("Unsafe reviewer image path")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if file_hash(target) != sha:
                    raise ValueError("Existing reviewer image differs: " + name)
                present += 1
            elif sha in sources:
                source = sources[sha]
                if sha not in verified:
                    if file_hash(source) != sha:
                        raise ValueError("Prior packet image differs: " + str(source))
                    verified.add(sha)
                # Copies keep the old and new immutable packets independent.
                shutil.copyfile(source, target)
                reused += 1
            else:
                missing[name] = sha
        request_path = packet / "transfer-request.json"
        if request_path.exists():
            request = json.loads(request_path.read_bytes())
            if request["study_id"] != study["study_id"] or any(needed.get(n) != s for n,s in request["files"].items()):
                raise ValueError("Prior transfer request differs")
        else:
            request = {"study_id": study["study_id"], "files": missing}
            request_path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        status("packaging_missing_images", reused=reused, present=present, missing=len(missing))
        if missing:
            remote_root = str(Path(remote_packet).parent.parent).replace("\\", "/")
            command = "python3 " + shlex.quote(remote_root + "/scripts/package_preference_delta.py") + " --packet-dir " + shlex.quote(remote_packet)
            receipt = json.loads(ssh(command, json.dumps(request).encode()))
            (packet / "transfer-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            archive, partial = packet / "image-delta.zip", packet / "image-delta.zip.partial"
            if not archive.exists():
                offset = partial.stat().st_size if partial.exists() else 0
                if offset > receipt["bytes"]:
                    raise ValueError("Partial archive exceeds the frozen archive size")
                status("downloading", reused=reused, images_to_download=receipt["files"],
                       bytes=receipt["bytes"], resume_offset=offset, transport=transport)
                if transport == "ssh-stream":
                    # Append precisely the missing suffix. The complete SHA-256 below
                    # binds both preserved prefix and new bytes before extraction.
                    command = "tail -c +" + str(offset + 1) + " -- " + shlex.quote(receipt["archive"])
                    with partial.open("ab") as destination:
                        subprocess.run(["ssh", "-oBatchMode=yes", "-oConnectTimeout=15",
                                        "-oServerAliveInterval=30", "-oServerAliveCountMax=3",
                                        host, command], stdout=destination, check=True)
                else:
                    batch = packet / "transfer.sftp"
                    batch.write_text('reget "' + receipt["archive"] + '" "' + partial.as_posix() + '"\n', encoding="utf-8")
                    subprocess.run(["sftp", "-oBatchMode=yes", "-oConnectTimeout=15", "-b", str(batch), host], check=True)
                if partial.stat().st_size != receipt["bytes"] or file_hash(partial) != receipt["sha256"]:
                    raise ValueError("Downloaded image archive differs")
                partial.replace(archive)
            if file_hash(archive) != receipt["sha256"]:
                raise ValueError("Saved image archive differs")
            status("extracting", images=receipt["files"])
            with zipfile.ZipFile(archive) as zipped:
                if set(zipped.namelist()) != set(request["files"]) or len(zipped.namelist()) != len(request["files"]):
                    raise ValueError("Downloaded image inventory differs")
                for name in request["files"]:
                    target = (packet / "dist" / name).resolve()
                    if (packet / "dist").resolve() not in target.parents:
                        raise ValueError("Unsafe downloaded image path")
                    data = zipped.read(name)
                    if hashlib.sha256(data).hexdigest() != needed[name]:
                        raise ValueError("Downloaded image checksum differs")
                    target.write_bytes(data)
        (packet / "Start review.cmd").write_bytes(b'@echo off\r\nstart "" "%~dp0dist\\index.html"\r\n')
        status("validating_images")
        result = validate(packet)
        (packet / "local-validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        status("ready", **result)
    except Exception as error:
        status("failed", error=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", required=True, type=Path)
    parser.add_argument("--remote-packet", required=True)
    parser.add_argument("--reuse-packet", action="append", type=Path, default=[])
    parser.add_argument("--host", default="daoqm@slurm.csse.rose-hulman.edu")
    parser.add_argument("--transport", choices=("ssh-stream", "sftp"), default="ssh-stream")
    args = parser.parse_args()
    recover(args.packet_dir, args.remote_packet, args.reuse_packet, args.host, args.transport)

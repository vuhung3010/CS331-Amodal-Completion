"""Prepare an isolated three-case UI fixture from a downloaded ZIP prefix."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--packet-dir", type=Path, default=ROOT / "output/human-preference-20261122")
parser.add_argument("--remote-packet")
parser.add_argument("--host", default="daoqm@slurm.csse.rose-hulman.edu")
args = parser.parse_args()
base = args.packet_dir.resolve()
site = base / "dist"
qa = base / "verification/browser/dist"
(qa / "assets").mkdir(parents=True, exist_ok=True)
study = json.loads((site / "study.json").read_bytes())
study["study_id"] = "qa-" + study["study_id"]
study["cases"] = study["cases"][:3]
study["eligible"] = 3
keys = json.loads((base / "COORDINATOR_ONLY/key.json").read_bytes())["cases"][:3]
hashes = {case["files"][name]: sha for case, key in zip(study["cases"], keys)
          for name, sha in key["display_sha256"].items()}
needed = set(hashes)
remote_images = {}
if args.remote_packet:
    command = "tar -C " + shlex.quote(args.remote_packet + "/dist") + " -cf - " + " ".join(map(shlex.quote, sorted(needed)))
    result = subprocess.run(["ssh", "-oBatchMode=yes", "-oConnectTimeout=15", args.host, command],
                            stdout=subprocess.PIPE, check=True)
    with tarfile.open(fileobj=io.BytesIO(result.stdout)) as archive:
        members = archive.getmembers()
        assert {m.name for m in members} == needed and all(m.isfile() for m in members)
        remote_images = {m.name: archive.extractfile(m).read() for m in members}
for name in needed:
    data = remote_images[name] if args.remote_packet else (site / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == hashes[name]
    (qa / name).write_bytes(data)
for name in ("index.html", "app.js", "core.js", "style.css"):
    shutil.copyfile(site / name, qa / name)
(qa / "study.json").write_text(json.dumps(study), encoding="utf-8")
(qa / "study.js").write_text("window.PREFERENCE_STUDY = " + json.dumps(study) + ";", encoding="utf-8")
(qa / "integrity.js").write_text("window.PREFERENCE_HASHES = " + json.dumps(hashes) + ";", encoding="utf-8")
print("Isolated three-case QA packet ready; no production ratings.")

"""Prepare the compact hosted UI; full native images stay in the offline packet."""
import argparse
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "sites/amodal-preference"
FILES = ("index.html", "style.css", "app.js", "core.js", "study.json", "study.js", "integrity.js")


def prepare(packet=None, site=SITE):
    site = Path(site)
    source = Path(packet) / "dist" if packet else site / "dist"
    destination = site / "out"
    destination.mkdir(exist_ok=True)
    if (destination / "study.json").exists():
        previous = json.loads((destination / "study.json").read_bytes())
        current = json.loads((source / "study.json").read_bytes())
        if previous["study_id"] != current["study_id"]:
            name = previous["round"]
            if not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in name):
                raise ValueError("Unsafe previous round identifier")
            archive = destination / "rounds" / name
            archive.mkdir(parents=True, exist_ok=True)
            for filename in FILES:
                original, saved = destination / filename, archive / filename
                if saved.exists() and saved.read_bytes() != original.read_bytes():
                    raise ValueError("Archived reviewer differs; preserve and reconcile it")
                if not saved.exists():
                    shutil.copyfile(original, saved)
    for name in FILES:
        shutil.copyfile(source / name, destination / name)
    page = (destination / "index.html").read_text(encoding="utf-8")
    page = page.replace('<script defer src="study.js"></script>',
                        '<script>window.PREFERENCE_LOCAL_IMAGES = true;</script>\n  <script defer src="study.js"></script>')
    (destination / "index.html").write_text(page, encoding="utf-8")
    manifest_path = site / ".openai/hosting.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["static"]["directory"] = "out"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if {path.name for path in destination.iterdir()} - {"rounds"} != set(FILES):
        raise ValueError("Unexpected hosted reviewer files")
    print(json.dumps({"hosted": str(destination), "files": len(FILES), "images": "local_folder"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", type=Path)
    parser.add_argument("--site-dir", type=Path, default=SITE)
    args = parser.parse_args()
    prepare(args.packet_dir, args.site_dir)

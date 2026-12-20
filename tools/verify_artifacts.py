"""Read-only verification of frozen artifacts without loading pickle or model weights."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    expected = json.loads((HERE/"manifests/E11.2_plan.json").read_text())["source_sha256"]
    for name, record in json.loads((HERE/"manifests/local_artifact_hashes.json").read_text()).items():
        expected[name] = record["expected"]
    missing = bad = verified = 0
    with zipfile.ZipFile(HERE/"artifacts/frozen_source.zip") as z:
        for name, sha in expected.items():
            member = "source_snapshots/runtime/"+name
            local = (args.project_root or (HERE/"local_inputs"))/name
            if args.project_root is None and member in z.namelist():
                actual = hashlib.sha256(z.read(member)).hexdigest()
            elif local.is_file():
                actual = digest(local)
            else:
                print("MISSING ", name)
                missing += 1
                continue
            if actual != sha:
                print("MISMATCH", name)
                bad += 1
            else:
                print("OK      ", name)
                verified += 1
    print(f"Verified={verified}; missing={missing}; mismatched={bad}")
    return int(bool(bad or (args.require_all and missing)))

if __name__ == "__main__":
    raise SystemExit(main())

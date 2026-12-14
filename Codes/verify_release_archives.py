"""Read-only preflight for the locally staged release ZIPs.
Run from repository root: python Codes/verify_release_archives.py --staging ..
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 1024 * 1024

def sha(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK), b""):
        h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--staging", type=Path, required=True)
    args = p.parse_args()
    staging = args.staging.resolve()
    with (ROOT / "data/splits/all_ids.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ids = {r["sample_id"] for r in rows}
    test = {r["sample_id"] for r in rows if r["split"] == "test"}
    counts = Counter(r["split"] for r in rows)
    assert len(rows) == len(ids) == 276 and counts == {"train":220,"val":28,"test":28}, counts
    manifest = json.loads((ROOT / "reference_results/MASTER_FINAL_EVALUATION/MASTER_EVALUATION_MANIFEST.json").read_text(encoding="utf-8"))
    assert test == set(manifest["test_images"]), "Test ID mismatch"
    report = {"split_counts":dict(counts), "archives":{}, "errors":[]}
    errors = report["errors"]
    def check(condition, message):
        if not condition:
            errors.append(message)
    archives = {
        "01_coral_code_and_results.zip":103,
        "02_coral_selected_dataset.zip":1385,
        "03_coral_model_checkpoints.zip":14,
        "04_coral_test_predictions.zip":28,
    }
    for filename, expected_count in archives.items():
        path = staging / filename
        if not path.is_file():
            errors.append("Missing " + filename)
            continue
        print("Checking", filename, flush=True)
        with path.open("rb") as f:
            digest = sha(f)
        item = {"bytes":path.stat().st_size,"sha256":digest}
        report["archives"][filename] = item
        try:
            with ZipFile(path) as z:
                members = [i for i in z.infolist() if not i.is_dir()]
                parts = [(i,PurePosixPath(i.filename.replace(chr(92),"/"))) for i in members]
                item["files"] = len(members)
                check(len(members) == expected_count, filename + ": unexpected file count")
                check(len({str(n) for _,n in parts}) == len(parts), filename + ": duplicate member paths")
                bad = z.testzip()
                check(bad is None, filename + ": CRC failed for " + str(bad))
                item["crc_ok"] = bad is None
                if filename.startswith("02"):
                    for folder, cls, suffix in [("images",None,".png"),("masks_semantic",None,".png"),("masks_binary","Coral",".tif"),("masks_binary","BrownAlgae",".tif"),("masks_binary","Sand",".tif")]:
                        names = [n.stem for _,n in parts if folder in n.parts and (cls is None or cls in n.parts) and n.suffix.lower()==suffix]
                        check(len(names)==276 and set(names)==ids, filename + ": tile mismatch in " + folder + "/" + str(cls))
                elif filename.startswith("03"):
                    item["checkpoint_sha256"] = {}
                    for model in ("resnet","dino","gate"):
                        name = PurePosixPath(manifest[model+"_checkpoint"]).name
                        matches = [i for i,n in parts if n.name==name]
                        if len(matches)!=1:
                            errors.append("Expected exactly one checkpoint: "+name)
                            continue
                        with z.open(matches[0]) as f:
                            actual = sha(f)
                        item["checkpoint_sha256"][model] = actual
                        check(actual == manifest[model+"_sha256"], model + ": original checkpoint SHA-256 mismatch")
                elif filename.startswith("04"):
                    names = [n.stem for _,n in parts if n.suffix.lower()==".npz"]
                    check(len(names)==28 and set(names)==test, filename + ": test prediction ID mismatch")
        except Exception as e:
            errors.append(filename + ": " + repr(e))
    report["status"] = "PASS" if not errors else "FAIL"
    out = staging / "coral_release_preflight.json"
    out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Report:", out)
    return 0 if not errors else 1

if __name__ == "__main__":
    raise SystemExit(main())

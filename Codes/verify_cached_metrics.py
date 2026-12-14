"""Recompute headline metrics from archived NPZ probabilities, not fresh inference."""
import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"ResNet34":"resnet_prob","DINOv3":"dino_prob","Equal fusion":"equal_prob",
        "UQ fusion":"uq_prob","Class-aware gate":"gate_prob"}
TOL = 0.0005  # numerical comparison tolerance for stored float16 probabilities

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging", type=Path, required=True)
    args = p.parse_args()
    staging = args.staging.resolve()
    refdir = ROOT / "reference_results/MASTER_FINAL_EVALUATION"
    manifest = json.loads((refdir / "MASTER_EVALUATION_MANIFEST.json").read_text(encoding="utf-8"))
    with (refdir / "Master_Overall_Metrics.csv").open(newline="", encoding="utf-8-sig") as f:
        refs = {row["model"]:row for row in csv.DictReader(f)}
    cms = {name:np.zeros((3,3),dtype=np.int64) for name in KEYS}
    valid_count = ignored_count = 0
    with ZipFile(staging / "04_coral_test_predictions.zip") as z:
        members = [i for i in z.infolist() if not i.is_dir() and i.filename.endswith(".npz")]
        ids = [PurePosixPath(i.filename).stem for i in members]
        if len(ids) != 28 or set(ids) != set(manifest["test_images"]):
            raise ValueError("Prediction IDs do not match frozen test set")
        for member in members:
            with np.load(io.BytesIO(z.read(member)), allow_pickle=False) as data:
                y = data["target"]
                if y.shape != (512,512) or not np.isin(y,[0,1,2,255]).all():
                    raise ValueError("Invalid target: " + member.filename)
                valid = y != 255
                if not np.array_equal(data["valid"].astype(bool),valid):
                    raise ValueError("Valid mask mismatch: " + member.filename)
                valid_count += int(valid.sum())
                ignored_count += int((~valid).sum())
                for model,key in KEYS.items():
                    prob = data[key].astype(np.float32)
                    if prob.shape != (3,512,512) or not np.isfinite(prob).all() or (prob<0).any() or (prob>1).any():
                        raise ValueError("Invalid probabilities: " + member.filename + " " + key)
                    pred = prob.argmax(axis=0)
                    cms[model] += np.bincount(3*y[valid].astype(np.int64)+pred[valid],minlength=9).reshape(3,3)
    report = {"method":"archived_float16_probabilities_only","tolerance":TOL,"evaluated_pixels":valid_count,"ignored_pixels":ignored_count,"models":{}}
    ok = valid_count == manifest["evaluated_pixels"] and ignored_count == manifest["ignored_pixels"]
    for model,cm in cms.items():
        tp = cm.diagonal().astype(float)
        support = cm.sum(0)+cm.sum(1)
        actual = {"pixel_accuracy":float(tp.sum()/cm.sum()),"mIoU":float(np.mean(tp/(support-tp))),"mDice":float(np.mean(2*tp/support))}
        delta = {k:actual[k]-float(refs[model][k]) for k in actual}
        passed = all(abs(v)<=TOL for v in delta.values())
        ok = ok and passed
        report["models"][model] = {"computed":actual,"difference":delta,"within_tolerance":passed,"confusion_matrix":cm.tolist()}
    report["status"] = "PASS" if ok else "FAIL"
    out = staging / "coral_cached_metrics_audit.json"
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())

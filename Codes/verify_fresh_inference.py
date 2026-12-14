"""Run the unmodified master evaluator in a new isolated directory.
No training; no changes to archived results or original checkpoints.
Only load the trusted, original checkpoint files after hash verification.
"""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference_results/MASTER_FINAL_EVALUATION"
PKGS = ["numpy", "pandas", "opencv-python", "torch", "torchvision",
        "timm", "segmentation-models-pytorch", "scikit-learn", "tqdm", "matplotlib"]
TOL = 0.0005
ARCHIVE_HASHES = {
    "02_coral_selected_dataset.zip":"d0a9019a4bbdd3796795c02d1d10c12174fbefc538521b7ea73eef06aa457873",
    "03_coral_model_checkpoints.zip":"0416510488ddb8250ca9f63103d0a9478168fa3f75fa548da4efec304ceb6855",
}
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def versions():
    result = {}
    for pkg in PKGS:
        try:
            result[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            result[pkg] = None
    return result

def environment():
    info = {"python":sys.version, "packages":versions()}
    try:
        import torch, torchvision, cv2, timm, segmentation_models_pytorch, sklearn
        info["cuda_available"] = torch.cuda.is_available()
        info["torch_cuda"] = torch.version.cuda
        info["dinov3_available"] = timm.is_model("vit_small_patch16_dinov3.lvd1689m")
        if info["cuda_available"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            torch.ones(1,device="cuda").add_(1)
        info["ready"] = bool(info["cuda_available"] and info["dinov3_available"])
    except Exception as exc:
        info["ready"] = False
        info["error"] = repr(exc)
    return info

def extract_member(z, source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with z.open(source) as src, target.open("wb") as dst:
        shutil.copyfileobj(src,dst)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging",type=Path,default=ROOT.parent)
    p.add_argument("--probe",action="store_true")
    a = p.parse_args()
    env = environment()
    print(json.dumps(env,indent=2),flush=True)
    if a.probe:
        return 0 if env["ready"] else 1
    if not env["ready"]:
        raise SystemExit("Environment not ready; use --probe first.")
    staging = a.staging.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    work = staging / ("fresh_inference_" + stamp)
    work.mkdir(parents=True,exist_ok=False)
    report = {"environment":env,"tolerance":TOL,"status":"FAIL"}
    dest = work / "fresh_inference_audit.json"
    try:
        for name,expected in ARCHIVE_HASHES.items():
            actual = sha(staging / name)
            if actual != expected:
                raise ValueError("Archive hash mismatch: "+name)
        reference = json.loads((REF/"MASTER_EVALUATION_MANIFEST.json").read_text(encoding="utf-8"))
        split = Path("Results/ResNet34_Selected276/dataset_split.csv")
        with (ROOT/split).open(newline="",encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        test=[r for r in rows if r["split"]=="test"]
        if len(rows)!=276 or len(test)!=28 or set(r["sample_id"] for r in test)!=set(reference["test_images"]):
            raise ValueError("Frozen split differs from reference")
        (work/split).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/split,work/split)
        with ZipFile(staging/"02_coral_selected_dataset.zip") as z:
            for row in test:
                for field in ("image","semantic_mask"):
                    rel=Path(row[field])
                    if rel.is_absolute() or ".." in rel.parts or rel.parts[:2]!=("data","Selected"):
                        raise ValueError("Unexpected dataset path: "+str(rel))
                    source="Data/"+"/".join(rel.parts[1:])
                    extract_member(z,source,work/rel)
        with ZipFile(staging/"03_coral_model_checkpoints.zip") as z:
            for model in ("resnet","dino","gate"):
                name=reference[model+"_checkpoint"]
                extract_member(z,name,work/name)
                if sha(work/name)!=reference[model+"_sha256"]:
                    raise ValueError("Checkpoint hash mismatch: "+model)
        with (work/"environment-freeze.txt").open("w",encoding="utf-8") as f:
            subprocess.run([sys.executable,"-m","pip","freeze"],stdout=f,check=True)
        print("Isolated workspace:",work,flush=True)
        with (work/"inference.log").open("w",encoding="utf-8") as log:
            proc=subprocess.Popen([sys.executable,"-u",str(ROOT/"Codes/master_final_evaluation.py")],
                cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            for line in proc.stdout:
                print(line,end="",flush=True)
                log.write(line)
            if proc.wait()!=0:
                raise RuntimeError("Master evaluation failed; inspect inference.log")
        out=work/"Results/MASTER_FINAL_EVALUATION"
        actual_manifest=json.loads((out/"MASTER_EVALUATION_MANIFEST.json").read_text(encoding="utf-8"))
        fields=["test_images","evaluated_pixels","ignored_pixels","resnet_sha256","dino_sha256","gate_sha256","fresh_inference","prediction_cache_used"]
        report["manifest_checks"]={k:actual_manifest[k]==reference[k] for k in fields}
        def metrics(path):
            with path.open(newline="",encoding="utf-8-sig") as f:
                return {r["model"]:r for r in csv.DictReader(f)}
        expected=metrics(REF/"Master_Overall_Metrics.csv")
        actual=metrics(out/"Master_Overall_Metrics.csv")
        report["models"]={}
        ok=all(report["manifest_checks"].values()) and set(actual)==set(expected)
        for model,row in expected.items():
            values={k:float(actual[model][k]) for k in ("pixel_accuracy","mIoU","mDice")}
            delta={k:v-float(row[k]) for k,v in values.items()}
            passed=all(math.isfinite(v) and abs(v)<=TOL for v in delta.values())
            report["models"][model]={"computed":values,"difference":delta,"within_tolerance":passed}
            ok=ok and passed
        report["status"]="PASS" if ok else "FAIL"
    except Exception as exc:
        report["error"]=repr(exc)
    finally:
        dest.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(report,indent=2))
        print("Report:",dest)
    return 0 if report["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())

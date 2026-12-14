"""Compare all fresh master numeric tables and regenerate Figures 3–7.

Run after verify_fresh_inference.py, in coral_5090. Writes only to the
chosen isolated fresh-inference workspace. Does not rerun training/inference.
Reports observed numerical differences without imposing one tolerance on
incompatible quantities such as pixel counts, percentages and ratios.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference_results/MASTER_FINAL_EVALUATION"
KEYS = {
    "Master_Boundary_Interior.csv":["model","region"],
    "Master_Class_Boundary_Interior.csv":["model","class","region"],
    "Master_Class_Complementarity.csv":["class"],
    "Master_Class_Metrics.csv":["model","class"],
    "Master_Confusion_Matrices.csv":["model","true_class","predicted_class"],
    "Master_Entropy_Agreement.csv":["group"],
    "Master_Oracle_Analysis.csv":["metric"],
    "Master_Overall_Metrics.csv":["model"],
    "Master_Per_Image_Metrics.csv":["sample_id"],
    "Master_Test_Class_Distribution.csv":["class"],
    "Master_Uncertainty_Deciles.csv":["model","decile"],
    "Master_Uncertainty_Summary.csv":["model"],
}
FIGS = [
    "Figure_03_Model_Complementarity",
    "Figure_04_Segmentation_Performance",
    "Figure_05_Uncertainty_Error_Relationship",
    "Figure_06_Confusion_Matrices",
    "Figure_07_Qualitative_Segmentation",
]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging",type=Path,default=ROOT.parent)
    p.add_argument("--work",type=Path)
    args=p.parse_args()
    if args.work:
        work=args.work.resolve()
    else:
        candidates=sorted(args.staging.resolve().glob("fresh_inference_*"),reverse=True)
        work=next((d for d in candidates if (d/"fresh_inference_audit.json").is_file() and json.loads((d/"fresh_inference_audit.json").read_text())["status"]=="PASS"),None)
        if work is None:
            raise SystemExit("No successful fresh inference workspace found.")
    audit=json.loads((work/"fresh_inference_audit.json").read_text())
    if audit["status"]!="PASS":
        raise SystemExit("Fresh inference did not pass.")
    out=work/"Results/MASTER_FINAL_EVALUATION"
    report={"work_name":work.name,"tables":{},"figures":{},"errors":[]}
    for filename,keys in KEYS.items():
        try:
            a=pd.read_csv(REF/filename).set_index(keys).sort_index()
            b=pd.read_csv(out/filename).set_index(keys).sort_index()
            if not a.index.is_unique or not b.index.is_unique or not a.index.equals(b.index) or set(a.columns)!=set(b.columns):
                raise ValueError("Table keys/columns differ or are nonunique.")
            cols={}
            for c in a.columns:
                x,y=a[c],b[c]
                if not pd.api.types.is_numeric_dtype(x):
                    if not x.fillna("").equals(y.fillna("")):
                        raise ValueError("Text field differs: "+c)
                    continue
                x=x.to_numpy(float); y=y.to_numpy(float)
                if not np.array_equal(np.isnan(x),np.isnan(y)):
                    raise ValueError("Missing value pattern differs: "+c)
                valid=np.isfinite(x)&np.isfinite(y)
                if not np.array_equal(np.isfinite(x),np.isfinite(y)):
                    raise ValueError("Nonfinite pattern differs: "+c)
                d=np.abs(y[valid]-x[valid])
                cols[c]={"max_abs":float(d.max()) if d.size else None,"mean_abs":float(d.mean()) if d.size else None}
            report["tables"][filename]={"rows":len(a),"columns":cols}
        except Exception as exc:
            report["errors"].append(filename+": "+repr(exc))
    for fig in FIGS:
        print("Generating",fig,flush=True)
        run=subprocess.run([sys.executable,"-u",str(ROOT/"Codes"/(fig+".py"))],cwd=work)
        report["figures"][fig]=run.returncode==0
        if run.returncode:
            report["errors"].append("Figure failed: "+fig)
    old=ROOT/"Results/Publication_Figures/Figure_07_Selected_Cases.csv"
    new=work/"Results/Publication_Figures/Figure_07_Selected_Cases.csv"
    if old.exists() and new.exists():
        report["figure07_original_case_ids"]=pd.read_csv(old)["sample_id"].tolist()
        report["figure07_fresh_case_ids"]=pd.read_csv(new)["sample_id"].tolist()
        report["figure07_case_ids_match"]=report["figure07_original_case_ids"]==report["figure07_fresh_case_ids"]
    report["status"]="REVIEW_REQUIRED" if not report["errors"] else "ERROR"
    dest=args.staging.resolve()/"coral_extended_reproduction.json"
    dest.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("Report:",dest,flush=True)
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())

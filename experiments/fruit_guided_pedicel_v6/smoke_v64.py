"""Check a published V6.4 revision, optionally smoke-train for exactly one epoch."""
import argparse
from datetime import datetime
from pathlib import Path
import os

from data_v6 import inside, read_json, sha
from refinement_v64 import ROOT


def check_dataset(root):
    m=read_json(root/"manifest.json")
    if m.get("revision")!="v6.4" or m.get("status")!="PASS":
        raise ValueError("BLOCKED: revision chưa có train/validation đủ điều kiện.")
    if sha(root/"data.yaml")!=m.get("data_sha256"): raise ValueError("data.yaml SHA mismatch")
    entries=m["selected"]
    if len({r["id"] for r in entries})!=len(entries): raise ValueError("Duplicate image ID")
    for split in ("train","val"):
        rows=[r for r in entries if r["split"]==split]
        if not {"fruit","calyx","pedicel"} <= {c for r in rows for c in r["classes"]}: raise ValueError("Missing anatomy class")
        for kind in ("image","label"):
            expected=set()
            for row in rows:
                path=inside(root,row[kind])
                if path.parent!=root/(kind+"s")/split or sha(path)!=row[kind+"_sha256"]: raise ValueError("Edited split or file")
                expected.add(path)
            if expected!=set((root/(kind+"s")/split).iterdir()): raise ValueError("Unexpected dataset files")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    root=args.revision.resolve()
    try: check_dataset(root)
    except (ValueError,OSError) as exc: parser.exit(2,str(exc)+"\n")
    if args.smoke:
        os.environ.setdefault("YOLO_CONFIG_DIR",str(ROOT/"runtime/settings"))
        os.environ.setdefault("YOLO_AUTOINSTALL","false")
        from pipeline_v6 import pretrained
        from ultralytics import YOLO
        model=YOLO(str(pretrained()))
        model.train(data=str(root/"data.yaml"),epochs=1,batch=4,imgsz=640,device=0,amp=True,workers=0,
                    mask_ratio=2,project=str(ROOT/"runs"),name="v64-smoke-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
                    save=True,plots=True)
    else: print("PASS · kiểm tra revision V6.4")


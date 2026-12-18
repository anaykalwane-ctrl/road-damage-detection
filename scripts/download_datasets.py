"""Stage 2 - download raw segmentation datasets into data/raw/.

Sources
  crack   : Ultralytics crack-seg (YOLO polygon format, public, no key needed)
  pothole : any Roboflow Universe *segmentation* project exported as "yolov8"
            (needs ROBOFLOW_API_KEY env var + --rf-workspace/--rf-project/--rf-version)

Examples
  python scripts/download_datasets.py --crack
  set ROBOFLOW_API_KEY=xxxx
  python scripts/download_datasets.py --pothole --rf-workspace <ws> --rf-project <proj> --rf-version 1
"""
import argparse
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CRACK_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip"


def download_crack() -> None:
    dest = RAW / "crack-seg"
    if dest.exists():
        print(f"[crack] already present: {dest}")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "crack-seg.zip"
    if zpath.exists() and zipfile.is_zipfile(zpath):
        print(f"[crack] using already downloaded {zpath}")
    else:
        print(f"[crack] downloading {CRACK_URL}")
        urllib.request.urlretrieve(CRACK_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():  # guard against path traversal
            if Path(m).is_absolute() or ".." in Path(m).parts:
                sys.exit(f"unsafe path in zip: {m}")
        z.extractall(dest)  # the zip has images/ and labels/ at its root
    zpath.unlink()
    # crack-seg.zip has no data.yaml; write one so prepare_dataset can read class names
    (dest / "data.yaml").write_text("names:\n  0: crack\n")
    print(f"[crack] ready: {dest}")


def download_pothole(ws: str, proj: str, ver: int) -> None:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Set ROBOFLOW_API_KEY first (free account at roboflow.com -> Settings -> API key).")
    from roboflow import Roboflow

    dest = RAW / f"pothole-{proj}-v{ver}"
    if dest.exists():
        print(f"[pothole] already present: {dest}")
        return
    rf = Roboflow(api_key=key)
    ds = rf.workspace(ws).project(proj).version(ver).download("yolov8", location=str(dest))
    print(f"[pothole] ready: {ds.location}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crack", action="store_true")
    ap.add_argument("--pothole", action="store_true")
    ap.add_argument("--rf-workspace")
    ap.add_argument("--rf-project")
    ap.add_argument("--rf-version", type=int, default=1)
    a = ap.parse_args()
    if not (a.crack or a.pothole):
        ap.error("choose --crack and/or --pothole")
    if a.crack:
        download_crack()
    if a.pothole:
        if not (a.rf_workspace and a.rf_project):
            ap.error("--pothole needs --rf-workspace and --rf-project")
        download_pothole(a.rf_workspace, a.rf_project, a.rf_version)
    print("free space left:", shutil.disk_usage(ROOT).free // 2**30, "GB")


if __name__ == "__main__":
    main()

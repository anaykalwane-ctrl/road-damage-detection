"""Stage 4 - train YOLOv8 segmentation (pothole + crack).

Defaults fit a 6 GB laptop GPU (RTX 3050): yolov8s-seg, 640px, batch 8, AMP.
If you get CUDA out-of-memory, lower --batch to 4 or use --model yolov8n-seg.pt.

  python training/train.py
  python training/train.py --model yolov8n-seg.pt --epochs 50 --batch 16
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "road-damage" / "data.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s-seg.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)  # keep low on Windows
    ap.add_argument("--name", default="road-damage")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    project = ROOT / "runs" / "segment"
    if a.resume:
        model = YOLO(project / a.name / "weights" / "last.pt")
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        model.train(
            data=str(DATA), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            workers=a.workers, device=0, amp=True, patience=25, cos_lr=True,
            project=str(project), name=a.name, exist_ok=True,
            # road imagery: horizontal flips fine, vertical flips are not realistic
            fliplr=0.5, flipud=0.0, degrees=5, hsv_v=0.5, mosaic=1.0, close_mosaic=10,
        )

    best = project / a.name / "weights" / "best.pt"
    if best.exists():
        (ROOT / "models").mkdir(exist_ok=True)
        shutil.copy2(best, ROOT / "models" / "best.pt")
        print(f"copied {best} -> models/best.pt")


if __name__ == "__main__":
    main()

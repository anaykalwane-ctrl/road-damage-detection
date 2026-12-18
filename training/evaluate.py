"""Stage 5 - evaluate the trained model: mAP, confusion matrix, FPS, and the best confidence threshold.

  python training/evaluate.py --split val    # tunes the threshold, saves models/thresholds.json
  python training/evaluate.py                # test split: final, unbiased precision/recall/mAP
  python training/evaluate.py --split val --weights runs/segment/road-damage/weights/best.pt

Outputs (plots incl. confusion_matrix.png, PR curves) go to runs/segment/eval-<split>/,
and a summary to runs/segment/eval-<split>/metrics.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "road-damage" / "data.yaml"


def measure_fps(model: YOLO, images: list[Path], imgsz: int, n: int = 200) -> dict:
    imgs = (images * (n // max(len(images), 1) + 1))[:n]
    for p in imgs[:10]:  # warm-up
        model.predict(p, imgsz=imgsz, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in imgs:
        model.predict(p, imgsz=imgsz, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"frames": len(imgs), "seconds": round(dt, 2), "fps_end_to_end": round(len(imgs) / dt, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    model = YOLO(a.weights)
    out = ROOT / "runs" / "segment"
    m = model.val(data=str(DATA), split=a.split, imgsz=a.imgsz, plots=True,
                  project=str(out), name=f"eval-{a.split}", exist_ok=True)

    names = model.names
    per_class = {}
    for i, c in enumerate(m.seg.ap_class_index):
        per_class[names[int(c)]] = {
            "box_mAP50": round(float(m.box.ap50[i]), 4),
            "mask_mAP50": round(float(m.seg.ap50[i]), 4),
            "mask_mAP50-95": round(float(m.seg.ap[i]), 4),
        }
    summary = {
        "weights": a.weights, "split": a.split,
        "box": {"mAP50": round(m.box.map50, 4), "mAP50-95": round(m.box.map, 4),
                "precision": round(m.box.mp, 4), "recall": round(m.box.mr, 4)},
        "mask": {"mAP50": round(m.seg.map50, 4), "mAP50-95": round(m.seg.map, 4),
                 "precision": round(m.seg.mp, 4), "recall": round(m.seg.mr, 4)},
        "per_class": per_class,
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
        "confusion_matrix": np.asarray(m.confusion_matrix.matrix).astype(int).tolist(),
        "confusion_matrix_labels": [*names.values(), "background"],
    }
    # Best operating point: the confidence where mask F1 (balance of precision and recall) peaks.
    px, f1 = np.asarray(m.seg.px), np.asarray(m.seg.f1_curve)
    if f1.size:
        i = int(f1.mean(0).argmax())
        summary["best_conf"] = round(float(px[i]), 3)
        summary["best_conf_per_class"] = {names[int(c)]: round(float(px[int(f1[k].argmax())]), 3)
                                          for k, c in enumerate(m.seg.ap_class_index)}
        summary["at_best_conf"] = {"precision": round(float(m.seg.mp), 4), "recall": round(float(m.seg.mr), 4),
                                   "f1": round(float(f1.mean(0)[i]), 4)}
        if a.split == "val":  # tune on validation only; the test split stays an unbiased check
            (ROOT / "models").mkdir(exist_ok=True)
            (ROOT / "models" / "thresholds.json").write_text(json.dumps(
                {"conf": summary["best_conf"], "per_class": summary["best_conf_per_class"],
                 "source": a.weights}, indent=2))
            print(f"saved tuned threshold conf={summary['best_conf']} to models/thresholds.json")

    imgs = sorted((DATA.parent / "images" / a.split).glob("*"))[:50]
    summary["fps"] = measure_fps(model, imgs, a.imgsz)

    path = out / f"eval-{a.split}" / "metrics.json"
    path.write_text(json.dumps(summary, indent=2))
    keys = ("box", "mask", "per_class", "best_conf", "best_conf_per_class", "at_best_conf", "fps")
    print(json.dumps({k: summary[k] for k in keys if k in summary}, indent=2))
    print(f"plots + metrics: {path.parent}")


if __name__ == "__main__":
    main()

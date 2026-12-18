"""Stage 3 - merge raw YOLO datasets into one 2-class segmentation dataset.

Target classes:  0 = pothole, 1 = crack
Every raw dataset under data/raw/ (each must contain a data.yaml with `names`)
is scanned recursively for images + matching YOLO label files. Source class
names are mapped by keyword (see KEYWORDS); unmatched classes are dropped.
Bounding-box-only lines (5 values) are converted to rectangle polygons unless
--skip-boxes is given. Everything is pooled, shuffled and split train/val/test.

  python scripts/prepare_dataset.py              # 80/10/10
  python scripts/prepare_dataset.py --split 0.7 0.2 0.1 --seed 7
"""
import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "road-damage"
TARGET = {0: "pothole", 1: "crack"}
KEYWORDS = {
    0: ["pothole", "pot-hole", "pot_hole", "d40"],
    1: ["crack", "d00", "d10", "d20", "alligator", "longitudinal", "transverse"],
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def map_names(names) -> dict[int, int]:
    if isinstance(names, list):
        names = dict(enumerate(names))
    mapping = {}
    for src_id, name in names.items():
        low = str(name).lower()
        for tgt, kws in KEYWORDS.items():
            if any(k in low for k in kws):
                mapping[int(src_id)] = tgt
                break
    return mapping


def label_for(img: Path) -> Path:
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")  # last "images" dir
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def convert(lbl: Path, mapping: dict[int, int], skip_boxes: bool) -> list[str]:
    out = []
    for line in lbl.read_text().splitlines():
        v = line.split()
        if not v or int(float(v[0])) not in mapping:
            continue
        cls = mapping[int(float(v[0]))]
        coords = v[1:]
        if len(coords) == 4:  # bbox -> rectangle polygon
            if skip_boxes:
                continue
            x, y, w, h = map(float, coords)
            pts = [x - w / 2, y - h / 2, x + w / 2, y - h / 2, x + w / 2, y + h / 2, x - w / 2, y + h / 2]
            coords = [f"{min(max(p, 0), 1):.6f}" for p in pts]
        elif len(coords) < 6 or len(coords) % 2:
            continue  # malformed polygon
        out.append(" ".join([str(cls), *coords]))
    return out


def collect(skip_boxes: bool):
    samples = []  # (image_path, label_lines, source_name)
    for ds in sorted(p for p in RAW.iterdir() if p.is_dir()):
        yml = next(ds.rglob("data.yaml"), None)
        if not yml:
            print(f"skip {ds.name}: no data.yaml")
            continue
        mapping = map_names(yaml.safe_load(yml.read_text())["names"])
        print(f"{ds.name}: class map {mapping}")
        for img in ds.rglob("*"):
            if img.suffix.lower() not in IMG_EXT or "images" not in img.parts:
                continue
            lbl = label_for(img)
            lines = convert(lbl, mapping, skip_boxes) if lbl.exists() else []
            samples.append((img, lines, ds.name))  # empty lines = background image
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-boxes", action="store_true")
    ap.add_argument("--max-background", type=float, default=0.1,
                    help="max fraction of images with no labels to keep")
    a = ap.parse_args()

    samples = collect(a.skip_boxes)
    pos = [s for s in samples if s[1]]
    bg = [s for s in samples if not s[1]]
    random.Random(a.seed).shuffle(bg)
    samples = pos + bg[: int(len(pos) * a.max_background)]
    random.Random(a.seed).shuffle(samples)
    if not samples:
        raise SystemExit("no samples found - run download_datasets.py first")

    if OUT.exists():
        shutil.rmtree(OUT)
    n = len(samples)
    n_tr, n_va = int(n * a.split[0]), int(n * a.split[1])
    splits = {"train": samples[:n_tr], "val": samples[n_tr:n_tr + n_va], "test": samples[n_tr + n_va:]}

    stats = {}
    for split, items in splits.items():
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        c = Counter()
        for i, (img, lines, src) in enumerate(items):
            stem = f"{src}_{i:06d}"
            shutil.copy2(img, OUT / "images" / split / f"{stem}{img.suffix.lower()}")
            (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            c.update(TARGET[int(l.split()[0])] for l in lines)
        stats[split] = (len(items), dict(c))

    (OUT / "data.yaml").write_text(yaml.safe_dump({
        "path": str(OUT.as_posix()), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": TARGET,
    }, sort_keys=False))
    for split, (cnt, c) in stats.items():
        print(f"{split:5s}: {cnt:6d} images  instances {c}")
    print(f"wrote {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()

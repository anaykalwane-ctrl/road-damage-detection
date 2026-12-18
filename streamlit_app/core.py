"""Helpers shared by the app pages."""
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import reports_db

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "best.pt"
DEMO_WEIGHTS = ROOT / "models" / "demo-pothole-seg.pt"
# pothole-only, no license on the model card - demo use only
DEMO_URL = "https://huggingface.co/keremberke/yolov8s-pothole-segmentation/resolve/main/best.pt"

COLORS = {"pothole": "#C2410C", "crack": "#0E7490"}
RGB = {"pothole": [234, 88, 12], "crack": [14, 165, 233]}
SEVERITY_ORDER = ["low", "medium", "high"]


def _secret(key: str):
    try:
        return st.secrets.get(key)
    except Exception:  # no secrets.toml locally
        return None


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


@st.cache_resource(show_spinner="Loading detection model...")
def load_model(allow_demo: bool = False):
    """Return (model, kind). kind is trained / demo / no-model / missing-lib / error.

    .pt files can execute code on load, so the third-party demo model is opt-in only.
    """
    if not (WEIGHTS.exists() or _secret("MODEL_URL") or allow_demo):
        return None, "no-model"  # nothing to load, so don't pay for the torch import
    try:
        from ultralytics import YOLO
    except ImportError:
        return None, "missing-lib"
    try:
        if not WEIGHTS.exists() and _secret("MODEL_URL"):
            _download(_secret("MODEL_URL"), WEIGHTS)
        if WEIGHTS.exists():
            return YOLO(str(WEIGHTS)), "trained"
        if not allow_demo:
            return None, "no-model"
        if not DEMO_WEIGHTS.exists():
            _download(DEMO_URL, DEMO_WEIGHTS)
        return YOLO(str(DEMO_WEIGHTS)), "demo"
    except Exception:
        return None, "error"


def get_model():
    return load_model(bool(st.session_state.get("use_demo", False)))


def severity_for(area_pct: float) -> str:
    # rough cut-offs, revisit after the road test
    if area_pct >= 5:
        return "high"
    if area_pct >= 1.5:
        return "medium"
    return "low"


@st.cache_data(max_entries=64, show_spinner=False)
def detect(image_bytes: bytes, conf: float, model_kind: str) -> tuple[bytes, list[dict]]:
    # model_kind is only here so the cache resets when the model changes
    model, _ = load_model(model_kind == "demo")
    img = to_rgb(image_bytes)
    r = model.predict(np.array(img), conf=conf, imgsz=640, verbose=False)[0]
    annotated = Image.fromarray(r.plot()[:, :, ::-1])  # BGR -> RGB
    found = []
    if r.boxes is not None and len(r.boxes):
        masks = r.masks.data.cpu().numpy() if r.masks is not None else None
        for i, (c, p) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())):
            if masks is not None:
                px = int(masks[i].sum())
                pct = 100 * px / masks[i].size
            else:
                px, pct = 0, 0.0
            name = str(model.names[int(c)]).lower()
            name = "pothole" if "pot" in name else "crack" if "crack" in name else name
            found.append({"damage_type": name, "confidence": round(float(p), 3), "mask_area_px": px,
                          "area_pct": round(pct, 2), "severity": severity_for(pct)})
    return to_jpeg(annotated), found


def to_rgb(image_bytes: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")


def to_jpeg(img: Image.Image, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def exif_gps(image_bytes: bytes):
    """(lat, lon) from the photo's EXIF, or None."""
    try:
        gps = Image.open(io.BytesIO(image_bytes)).getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None
        to_deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        lat, lon = to_deg(gps[2]), to_deg(gps[4])
        if gps.get(1) == "S":
            lat = -lat
        if gps.get(3) == "W":
            lon = -lon
        return round(lat, 6), round(lon, 6)
    except Exception:
        return None


def browser_location():
    # browsers only allow this on https or localhost
    try:
        from streamlit_geolocation import streamlit_geolocation
    except ImportError:
        return None
    loc = streamlit_geolocation() or {}
    if loc.get("latitude") is None or loc.get("longitude") is None:
        return None
    return round(float(loc["latitude"]), 6), round(float(loc["longitude"]), 6)


def geolocation_available() -> bool:
    try:
        import streamlit_geolocation  # noqa: F401
        return True
    except ImportError:
        return False


@st.cache_resource
def db():
    return reports_db.connect()


def load_reports() -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT id, damage_type, severity, status, confidence, times_seen, area_pct, latitude, longitude, "
        "first_seen, last_seen FROM reports ORDER BY last_seen DESC", db())


def report_photo(report_id: int) -> bytes | None:
    row = db().execute("SELECT image_jpeg FROM reports WHERE id=?", (report_id,)).fetchone()
    return row["image_jpeg"] if row else None

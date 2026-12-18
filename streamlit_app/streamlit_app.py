"""Road damage detector - Streamlit app.

Run locally:   streamlit run streamlit_app/streamlit_app.py
Model weights: models/best.pt (from training/train.py), or set MODEL_URL in
               Streamlit secrets to a direct download link (e.g. a GitHub release asset).
"""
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
COLORS = {"pothole": "#ff6a1a", "crack": "#2bb3e0"}

st.set_page_config(page_title="Road damage detector", page_icon=":material/add_road:", layout="wide")


# ---------- model ----------
def _secret(key: str):
    try:
        return st.secrets.get(key)
    except Exception:  # no secrets.toml locally
        return None


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not WEIGHTS.exists():
        url = _secret("MODEL_URL")
        if not url:
            return None
        WEIGHTS.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(url, WEIGHTS)
    from ultralytics import YOLO  # heavy import, only when weights exist
    return YOLO(str(WEIGHTS))


@st.cache_resource
def db():
    return reports_db.connect()


# ---------- helpers ----------
def exif_gps(img: Image.Image):
    """Return (lat, lon) from a phone photo's EXIF, or None."""
    try:
        gps = img.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None
        to_deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        lat, lon = to_deg(gps[2]), to_deg(gps[4])
        if gps.get(1) == "S":
            lat = -lat
        if gps.get(3) == "W":
            lon = -lon
        return lat, lon
    except Exception:
        return None


def browser_location():
    """Ask the browser for GPS via a button (needs HTTPS). Returns (lat, lon) or None."""
    try:
        from streamlit_geolocation import streamlit_geolocation
    except ImportError:
        return None
    loc = streamlit_geolocation() or {}
    if loc.get("latitude") is None or loc.get("longitude") is None:
        return None
    return float(loc["latitude"]), float(loc["longitude"])


def detect(model, img: Image.Image, conf: float):
    r = model.predict(np.array(img), conf=conf, imgsz=640, verbose=False)[0]
    annotated = Image.fromarray(r.plot()[:, :, ::-1])  # BGR -> RGB
    found = []
    if r.boxes is not None and len(r.boxes):
        masks = r.masks.data.cpu().numpy() if r.masks is not None else None
        for i, (c, p) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())):
            area = int(masks[i].sum()) if masks is not None else 0
            found.append({"damage_type": model.names[int(c)], "confidence": float(p), "mask_area_px": area})
    return annotated, found


def jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=80)
    return buf.getvalue()


def load_reports() -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT id, damage_type, latitude, longitude, confidence, mask_area_px, "
        "times_seen, first_seen, last_seen, status FROM reports ORDER BY last_seen DESC", db())
    df["color"] = df["damage_type"].map(COLORS).fillna("#888888")
    return df


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05,
                     help="Higher = fewer false alarms, more missed damage.")
    radius = st.slider("Duplicate radius (m)", 3, 30, 10,
                       help="A detection of the same type within this distance updates the existing report.")
    st.caption("Reports are stored in SQLite. On Streamlit Cloud the file resets when the app restarts.")

model = load_model()

st.title("Road damage detector")
st.caption("YOLOv8 segmentation for potholes and cracks, with GPS reports and duplicate merging.")

if model is None:
    st.warning(
        "No trained model yet. Train one with `python training/train.py`, then commit `models/best.pt` "
        "or set `MODEL_URL` in the app's secrets. The map and reports below still work.",
        icon=":material/model_training:")

tab_detect, tab_map = st.tabs([":material/photo_camera: Detect", ":material/map: Map and reports"])

# ---------- detect ----------
with tab_detect:
    src = st.segmented_control("Image source", ["Upload photo", "Camera"], default="Upload photo")
    if src == "Camera":
        file = st.camera_input("Point at the road")
    else:
        file = st.file_uploader("Road photo", type=["jpg", "jpeg", "png", "webp"],
                                help="Phone photos with location turned on carry GPS, read automatically.")

    if file is not None:
        raw = Image.open(file)
        gps, gps_src = exif_gps(raw), "photo"
        img = ImageOps.exif_transpose(raw).convert("RGB")

        if not gps:
            st.caption("No GPS in this image. Tap the location button to use your phone's GPS, or type it in.")
            loc = browser_location()
            if loc:
                gps, gps_src = loc, "your device"

        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", -90.0, 90.0, gps[0] if gps else 18.5204, format="%.6f")
        lon = c2.number_input("Longitude", -180.0, 180.0, gps[1] if gps else 73.8567, format="%.6f")
        if gps:
            st.caption(f"GPS from {gps_src}.")

        if model is None:
            st.image(img, caption="Original")
        else:
            with st.spinner("Detecting..."):
                annotated, found = detect(model, img, conf)
            left, right = st.columns(2)
            left.image(img, caption="Original")
            right.image(annotated, caption="Detections")

            if not found:
                st.success("No damage detected at this threshold.", icon=":material/check_circle:")
            else:
                st.dataframe(pd.DataFrame(found), hide_index=True,
                             column_config={"confidence": st.column_config.ProgressColumn(
                                 "confidence", min_value=0.0, max_value=1.0, format="%.2f")})
                if st.button("Save report", type="primary", icon=":material/add_location:"):
                    photo = jpeg(annotated)
                    # one report per damage type per photo: keep the strongest detection
                    best = {}
                    for d in found:
                        if d["confidence"] > best.get(d["damage_type"], {}).get("confidence", 0):
                            best[d["damage_type"]] = d
                    for d in best.values():
                        rid, merged = reports_db.upsert(db(), d["damage_type"], lat, lon, d["confidence"],
                                                        d["mask_area_px"], photo, radius)
                        st.toast(f"{d['damage_type']}: {'merged into' if merged else 'new'} report #{rid}")

# ---------- map ----------
with tab_map:
    df = load_reports()
    m1, m2, m3 = st.columns(3)
    m1.metric("Potholes", int((df["damage_type"] == "pothole").sum()))
    m2.metric("Cracks", int((df["damage_type"] == "crack").sum()))
    m3.metric("Total sightings", int(df["times_seen"].sum()) if len(df) else 0)

    if df.empty:
        st.info("No reports yet. Detect damage in a photo and save it.", icon=":material/info:")
    else:
        kinds = st.pills("Show", list(COLORS), default=list(COLORS), selection_mode="multi")
        view = df[df["damage_type"].isin(kinds or [])]
        st.map(view, latitude="latitude", longitude="longitude", color="color", size=6)
        st.dataframe(view.drop(columns=["color"]), hide_index=True)

        pick = st.selectbox("View report photo", view["id"].tolist(), index=None, placeholder="Report id")
        if pick is not None:
            row = db().execute("SELECT image_jpeg FROM reports WHERE id=?", (pick,)).fetchone()
            if row and row["image_jpeg"]:
                st.image(row["image_jpeg"], caption=f"Report #{pick}")

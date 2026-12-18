import hashlib

import pandas as pd
import streamlit as st

import core
import reports_db

st.title("Detect road damage", icon=":material/add_a_photo:")
st.caption("Upload road photos or use the camera. Damage is outlined, rated by severity and saved with its location.")

model, kind = core.get_model()
if kind == "demo":
    st.info("A third-party pothole-only model is in use. Cracks won't be detected until you add your own "
            "`models/best.pt`.", title="Demo model", icon=":material/science:")
elif kind == "no-model":
    st.warning("Train one with `python training/train.py` (it saves `models/best.pt`), or switch on the demo "
               "model in the sidebar to try the app. Until then photos are shown without detection.",
               title="No detection model yet", icon=":material/model_training:")
elif kind == "missing-lib":
    st.error("Install it with `pip install -r requirements.txt`, then restart the app.",
             title="Ultralytics isn't installed", icon=":material/error:")
elif kind == "error":
    st.error("Check that `models/best.pt` is a valid YOLOv8 file and that the app can reach the internet "
             "for the demo model.", title="The detection model couldn't be loaded", icon=":material/error:")

conf = st.session_state.get("conf", 0.35)
radius = st.session_state.get("radius", 10)
st.session_state.setdefault("lat", None)
st.session_state.setdefault("lon", None)
st.session_state.setdefault("saved", set())

source = st.segmented_control("Image source", ["Upload photos", "Use camera"], default="Upload photos",
                              required=True, key="source")
if source == "Use camera":
    shot = st.camera_input("Take a photo of the road", key="camera")
    files = [shot] if shot else []
else:
    files = st.file_uploader("Road photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                             key="uploads",
                             help="Photos taken with location turned on carry GPS, which is read automatically.")

if not files:
    with st.container(border=True):
        st.subheader("Tips for good results", icon=":material/lightbulb:")
        st.markdown(
            "- Point the camera at the road ahead, about 2–5 m away, not straight down from far above.\n"
            "- Turn on location for your camera app so each photo carries its own GPS.\n"
            "- Daylight works best. Avoid strong glare and deep shadow.\n"
            "- You can upload many photos at once and save them all in one go."
        )
    st.stop()

# location
with st.container(border=True):
    st.subheader("Location", icon=":material/location_on:")
    st.caption("Photos with GPS use their own location. All other photos use the location below.")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        if core.geolocation_available():
            loc = core.browser_location()
            if loc and loc != st.session_state.get("_last_loc"):
                st.session_state["_last_loc"] = loc
                st.session_state["lat"], st.session_state["lon"] = loc
                st.rerun()
        st.number_input("Latitude", -90.0, 90.0, value=None, format="%.6f", key="lat", placeholder="e.g. 18.520400")
        st.number_input("Longitude", -180.0, 180.0, value=None, format="%.6f", key="lon",
                        placeholder="e.g. 73.856700")
manual = (st.session_state["lat"], st.session_state["lon"])
manual = manual if None not in manual else None

# detection
results = []
with st.spinner(f"Checking {len(files)} photo{'s' if len(files) > 1 else ''}..."):
    for f in files:
        data = f.getvalue()
        gps = core.exif_gps(data)
        annotated, dets = core.detect(data, conf, kind) if model is not None else (None, [])
        where = gps or manual
        results.append({
            "name": getattr(f, "name", "camera photo"), "data": data, "annotated": annotated, "dets": dets,
            "where": where, "gps_src": "photo" if gps else ("entered" if manual else None),
            "key": hashlib.sha1(data + repr(where).encode()).hexdigest(),
        })

all_dets = [d for r in results for d in r["dets"]]
to_save = [r for r in results if r["dets"] and r["where"] and r["key"] not in st.session_state["saved"]]
need_loc = [r for r in results if r["dets"] and not r["where"]]

with st.grid(4):
    st.metric("Photos checked", len(results), border=True)
    st.metric("Potholes", sum(d["damage_type"] == "pothole" for d in all_dets), border=True)
    st.metric("Cracks", sum(d["damage_type"] == "crack" for d in all_dets), border=True)
    st.metric("Need a location", len(need_loc), border=True)

# save
with st.container(horizontal=True, vertical_alignment="center"):
    clicked = st.button(f"Save {len(to_save)} report{'s' if len(to_save) != 1 else ''}", type="primary",
                        icon=":material/add_location_alt:", disabled=not to_save)
    if need_loc:
        st.caption(f"{len(need_loc)} photo(s) with damage have no GPS. Enter a location above to save them.")
    elif not all_dets and model is not None:
        st.caption("No damage found at this confidence threshold. Lower it in the sidebar to see weaker detections.")

if clicked:
    con = core.db()
    lines = []
    for r in to_save:
        best = {}  # one report per damage type per photo: keep the strongest detection
        for d in r["dets"]:
            if d["confidence"] > best.get(d["damage_type"], {}).get("confidence", 0):
                best[d["damage_type"]] = d
        for d in best.values():
            rid, merged = reports_db.upsert(con, d["damage_type"], r["where"][0], r["where"][1], d["confidence"],
                                            d["mask_area_px"], r["annotated"], radius, d["area_pct"], d["severity"])
            lines.append(f"- {r['name']}: {d['damage_type']} "
                         f"{'merged into existing' if merged else 'saved as new'} report #{rid}")
        st.session_state["saved"].add(r["key"])
    st.session_state["last_save"] = lines
    st.rerun()

if st.session_state.get("last_save"):
    st.success("\n".join(st.session_state.pop("last_save")), title="Reports saved", icon=":material/check_circle:")
    st.page_link("app_pages/reports.py", label="Open the map", icon=":material/map:")

# per-photo results
for r in results:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{r['name']}**")
            if r["gps_src"] == "photo":
                st.badge("GPS from photo", icon=":material/my_location:", color="green")
            elif r["gps_src"] == "entered":
                st.badge("Entered location", icon=":material/edit_location:", color="blue")
            else:
                st.badge("No location", icon=":material/location_off:", color="gray")
            if r["key"] in st.session_state["saved"]:
                st.badge("Saved", icon=":material/check:", color="green")
            if r["dets"]:
                worst = max((d["severity"] for d in r["dets"]), key=core.SEVERITY_ORDER.index)
                st.badge(f"Severity: {worst}", icon=":material/warning:",
                         color={"low": "yellow", "medium": "orange", "high": "red"}[worst])
            elif model is not None:
                st.badge("No damage found", icon=":material/check_circle:", color="green")

        left, right = st.columns(2)
        left.image(r["data"], caption="Original", alt=f"Road photo {r['name']}")
        if r["annotated"] is not None:
            n = len(r["dets"])
            right.image(r["annotated"], caption="Detections",
                        alt=f"{n} damage area{'s' if n != 1 else ''} outlined in {r['name']}")
        if r["dets"]:
            st.dataframe(
                pd.DataFrame(r["dets"]).drop(columns=["mask_area_px"]), hide_index=True,
                column_config={
                    "damage_type": "Type",
                    "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0,
                                                                  format="%.2f"),
                    "area_pct": st.column_config.NumberColumn("Area of image", format="%.2f%%"),
                    "severity": "Severity",
                },
                alt=f"Damage found in {r['name']} with confidence and severity",
            )

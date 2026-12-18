# streamlit run streamlit_app/streamlit_app.py
import streamlit as st

import core

st.set_page_config(page_title="Road damage detector", page_icon=":material/add_road:", layout="wide")

pages = [
    st.Page("app_pages/detect.py", title="Detect damage", icon=":material/add_a_photo:", default=True),
    st.Page("app_pages/reports.py", title="Map and reports", icon=":material/map:"),
    st.Page("app_pages/about.py", title="How it works", icon=":material/info:"),
]
pg = st.navigation(pages)

with st.sidebar:
    st.header("Detection settings", icon=":material/tune:")
    st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05, key="conf",
              help="Higher means fewer false alarms but more missed damage.")
    st.slider("Duplicate radius (m)", 3, 30, 10, key="radius",
              help="A detection of the same type within this distance updates the existing report "
                   "instead of creating a new one.")

    if not core.WEIGHTS.exists():
        st.toggle("Use third-party demo model", key="use_demo",
                  help="A public pothole-only model from Hugging Face, for trying the app before your own model "
                       "is trained. It is not vetted, and model files can run code when loaded, so only switch "
                       "this on if you accept that.")
    _, kind = core.get_model()
    label, color, icon = {
        "trained": ("Your trained model", "green", ":material/verified:"),
        "demo": ("Demo model: potholes only", "orange", ":material/science:"),
        "no-model": ("No model trained yet", "gray", ":material/model_training:"),
        "missing-lib": ("Model library not installed", "red", ":material/error:"),
        "error": ("Model failed to load", "red", ":material/error:"),
    }[kind]
    st.badge(label, icon=icon, color=color)
    st.caption("Reports are stored in SQLite. On Streamlit Cloud they reset when the app restarts.")

pg.run()

import streamlit as st

import core

st.title("How it works", icon=":material/info:")

st.mermaid_chart(
    """
flowchart LR
    A[Road photo<br/>+ GPS] --> B[YOLOv8<br/>segmentation]
    B --> C[Pothole and crack<br/>outlines]
    C --> D{Same type<br/>within radius?}
    D -- yes --> E[Update existing<br/>report]
    D -- no --> F[New report]
    E --> G[Map and reports]
    F --> G
"""
)

with st.grid(3, gap="medium"):
    with st.container(border=True, height="stretch"):
        st.subheader("Detection", icon=":material/center_focus_strong:")
        st.markdown("A YOLOv8 segmentation model outlines each pothole and crack pixel by pixel and gives a "
                    "confidence score. The confidence threshold in the sidebar hides weaker detections.")
    with st.container(border=True, height="stretch"):
        st.subheader("Severity", icon=":material/warning:")
        st.markdown("Severity comes from how much of the photo the damage covers: **high** at 5% or more, "
                    "**medium** from 1.5%, otherwise **low**. These are starting values to tune after the road "
                    "test.")
    with st.container(border=True, height="stretch"):
        st.subheader("No duplicates", icon=":material/join:")
        st.markdown("A new detection of the same type within the duplicate radius (10 m by default) updates the "
                    "existing report and counts the sighting, instead of adding a second pin.")

st.subheader("Model in use", icon=":material/model_training:")
_, kind = core.load_model()
if kind == "trained":
    st.markdown("Your own trained model from `models/best.pt`, detecting potholes and cracks.")
elif kind == "demo":
    st.markdown(
        "A public pothole-only model ([keremberke/yolov8s-pothole-segmentation]"
        "(https://huggingface.co/keremberke/yolov8s-pothole-segmentation)), used until your own model is "
        "trained. Its model card states no license, so use it for demos only. To switch, train with "
        "`python training/train.py` and add `models/best.pt`."
    )
else:
    st.markdown("No model is loaded. Install the requirements and add `models/best.pt`.")

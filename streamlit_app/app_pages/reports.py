import pandas as pd
import pydeck as pdk
import streamlit as st

import core
import reports_db

st.title("Map and reports", icon=":material/map:")

df = core.load_reports()
open_ = df[df["status"] != "fixed"]

with st.grid(4):
    st.metric("Open potholes", int((open_["damage_type"] == "pothole").sum()), border=True)
    st.metric("Open cracks", int((open_["damage_type"] == "crack").sum()), border=True)
    st.metric("High severity, open", int((open_["severity"] == "high").sum()), border=True)
    st.metric("Fixed", int((df["status"] == "fixed").sum()), border=True)

if df.empty:
    with st.container(border=True):
        st.subheader("No reports yet", icon=":material/location_off:")
        st.markdown("Detect damage in a photo and save it. Each report appears here as a pin on the map.")
        st.page_link("app_pages/detect.py", label="Detect damage", icon=":material/add_a_photo:")
    st.stop()

# ---------- filters ----------
with st.container(horizontal=True, vertical_alignment="bottom"):
    kinds = st.pills("Type", ["pothole", "crack"], default=["pothole", "crack"], selection_mode="multi", key="f_type")
    statuses = st.pills("Status", reports_db.STATUSES, default=["open", "in repair"], selection_mode="multi",
                        key="f_status")
    sev = st.pills("Severity", core.SEVERITY_ORDER, default=core.SEVERITY_ORDER, selection_mode="multi",
                   key="f_sev")

view = df[df["damage_type"].isin(kinds or []) & df["status"].isin(statuses or []) & df["severity"].isin(sev or [])]
st.caption(f"Showing {len(view)} of {len(df)} reports. Pin size grows with the number of sightings.")

# ---------- map ----------
if view.empty:
    st.info("No reports match these filters.", icon=":material/filter_alt_off:")
else:
    pts = view.assign(
        color=view["damage_type"].map(core.RGB).apply(lambda c: (c or [120, 120, 120]) + [210]),
        radius=4 + 2 * view["times_seen"].clip(upper=10),
        conf_txt=(view["confidence"] * 100).round().astype(int).astype(str) + "%",
    )
    layer = pdk.Layer("ScatterplotLayer", data=pts, get_position=["longitude", "latitude"], get_fill_color="color",
                      get_radius="radius", radius_units="meters", radius_min_pixels=6, radius_max_pixels=30,
                      stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1.5, pickable=True)
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=float(pts["latitude"].mean()),
                                         longitude=float(pts["longitude"].mean()), zoom=15),
        tooltip={"html": "<b>#{id} {damage_type}</b><br/>Severity: {severity}<br/>Seen {times_seen} times"
                         "<br/>Confidence: {conf_txt}<br/>Status: {status}"},
    )
    st.pydeck_chart(deck, height=440, alt=f"Map of {len(view)} road damage reports; orange pins are potholes, "
                                         "blue pins are cracks")

# ---------- table + details ----------
table = view.assign(last_seen=pd.to_datetime(view["last_seen"], utc=True)).reset_index(drop=True)


def _row_selected():
    rows = st.session_state["table"].selection.rows
    if rows:
        st.session_state["pick"] = int(table.iloc[rows[0]]["id"])


st.dataframe(
    table.drop(columns=["first_seen"]), hide_index=True, key="table", on_select=_row_selected,
    selection_mode="single-row",
    column_config={
        "id": st.column_config.NumberColumn("Report", format="#%d"),
        "damage_type": "Type",
        "severity": "Severity",
        "status": "Status",
        "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
        "times_seen": st.column_config.NumberColumn("Seen", format="%d×"),
        "area_pct": st.column_config.NumberColumn("Area of image", format="%.2f%%"),
        "latitude": st.column_config.NumberColumn("Latitude", format="%.6f"),
        "longitude": st.column_config.NumberColumn("Longitude", format="%.6f"),
        "last_seen": st.column_config.DatetimeColumn("Last seen", format="D MMM YYYY, HH:mm"),
    },
    alt="Road damage reports with type, severity, status and location",
)

labels = {int(r.id): f"#{r.id} {r.damage_type}, {r.severity} severity, {r.status}" for r in table.itertuples()}
if st.session_state.get("pick") not in labels:
    st.session_state["pick"] = None  # picked report was filtered out or deleted
with st.container(horizontal=True, vertical_alignment="bottom"):
    st.selectbox("Open a report", list(labels), index=None, format_func=labels.get, key="pick",
                 placeholder="Choose a report, or select a row in the table")
    st.download_button("Download CSV", view.to_csv(index=False).encode(), "road-damage-reports.csv", "text/csv",
                       icon=":material/download:")


@st.dialog("Delete report")
def confirm_delete(rid: int):
    st.write(f"Delete report #{rid} permanently? This can't be undone.")
    if st.button("Delete", type="primary", icon=":material/delete:"):
        reports_db.delete(core.db(), rid)
        st.rerun()


if st.session_state["pick"] is not None:
    rid = int(st.session_state["pick"])
    rec = table[table["id"] == rid].iloc[0]
    with st.container(border=True):
        st.subheader(f"Report #{rid}: {rec['damage_type']}", icon=":material/location_on:")
        photo_col, info_col = st.columns([3, 2])
        photo = core.report_photo(rid)
        if photo:
            photo_col.image(photo, alt=f"Saved photo of {rec['damage_type']} report {rid} with damage outlined")
        with info_col:
            st.markdown(
                f"**Severity:** {rec['severity']}  \n**Confidence:** {rec['confidence']:.0%}  \n"
                f"**Seen:** {rec['times_seen']} times  \n**Last seen:** {rec['last_seen']:%d %b %Y, %H:%M} UTC  \n"
                f"**Location:** {rec['latitude']:.6f}, {rec['longitude']:.6f}"
            )
            st.link_button("Open in Google Maps", icon=":material/directions:",
                           url=f"https://www.google.com/maps?q={rec['latitude']},{rec['longitude']}")
            new_status = st.segmented_control("Status", reports_db.STATUSES, default=rec["status"], required=True,
                                              key=f"status_{rid}")
            if new_status != rec["status"]:
                reports_db.set_status(core.db(), rid, new_status)
                st.toast(f"Report #{rid} marked {new_status}", icon=":material/check:")
                st.rerun()
            if st.button("Delete report", icon=":material/delete:", key=f"del_{rid}"):
                confirm_delete(rid)

"""Requirement tests for the road damage detector.

Run:  python -m pytest tests -q
Each test names the project requirement it checks. Model accuracy (precision, recall, mAP)
is measured separately by training/evaluate.py once a model is trained.
"""
import io
import sqlite3
import sys
from pathlib import Path

import pytest
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "streamlit_app"))
sys.path.insert(0, str(ROOT / "scripts"))

import core  # noqa: E402
import prepare_dataset  # noqa: E402
import reports_db  # noqa: E402

JPEG = b"\xff\xd8fake"


@pytest.fixture
def con(tmp_path):
    return reports_db.connect(tmp_path / "test.db")


def offset(lat, metres_north):
    return lat + metres_north / 111_320


# Stage 8: duplicate prevention

def test_same_type_within_radius_is_merged(con):
    rid, merged = reports_db.upsert(con, "pothole", 18.5204, 73.8567, 0.80, 100, JPEG)
    rid2, merged2 = reports_db.upsert(con, "pothole", offset(18.5204, 6), 73.8567, 0.70, 100, JPEG)
    assert (merged, merged2, rid2) == (False, True, rid)
    assert con.execute("SELECT times_seen FROM reports WHERE id=?", (rid,)).fetchone()[0] == 2


def test_same_type_outside_radius_is_new(con):
    reports_db.upsert(con, "pothole", 18.5204, 73.8567, 0.8, 100, JPEG)
    _, merged = reports_db.upsert(con, "pothole", offset(18.5204, 15), 73.8567, 0.8, 100, JPEG)
    assert merged is False
    assert con.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 2


def test_different_type_at_same_spot_is_new(con):
    reports_db.upsert(con, "pothole", 18.5204, 73.8567, 0.8, 100, JPEG)
    _, merged = reports_db.upsert(con, "crack", 18.5204, 73.8567, 0.8, 100, JPEG)
    assert merged is False


def test_radius_setting_is_respected(con):
    reports_db.upsert(con, "pothole", 18.5204, 73.8567, 0.8, 100, JPEG)
    _, merged = reports_db.upsert(con, "pothole", offset(18.5204, 20), 73.8567, 0.8, 100, JPEG, radius_m=25)
    assert merged is True


def test_merge_keeps_clearest_photo(con):
    rid, _ = reports_db.upsert(con, "pothole", 18.5204, 73.8567, 0.60, 100, b"low", severity="low")
    reports_db.upsert(con, "pothole", 18.5204, 73.8567, 0.90, 200, b"high", severity="high")
    reports_db.upsert(con, "pothole", 18.5204, 73.8567, 0.50, 50, b"worse", severity="low")
    row = con.execute("SELECT confidence, image_jpeg, severity, times_seen FROM reports WHERE id=?",
                      (rid,)).fetchone()
    assert (row[0], row[1], row[2], row[3]) == (0.90, b"high", "high", 3)


def test_merge_works_far_from_equator(con):
    # longitude degrees shrink with latitude; 8 m east at 60N must still merge
    lat = 60.0
    dlon = 8 / (111_320 * 0.5)
    reports_db.upsert(con, "crack", lat, 10.0, 0.8, 100, JPEG)
    _, merged = reports_db.upsert(con, "crack", lat, 10.0 + dlon, 0.8, 100, JPEG)
    assert merged is True


def test_haversine_known_distance():
    # 1 degree of latitude is about 111.2 km
    assert reports_db.haversine_m(0, 0, 1, 0) == pytest.approx(111_195, rel=1e-3)


# Report management (dashboard)

def test_status_update_and_validation(con):
    rid, _ = reports_db.upsert(con, "pothole", 18.5, 73.8, 0.8, 100, JPEG)
    reports_db.set_status(con, rid, "in repair")
    assert con.execute("SELECT status FROM reports WHERE id=?", (rid,)).fetchone()[0] == "in repair"
    with pytest.raises(ValueError):
        reports_db.set_status(con, rid, "lost")


def test_delete_report(con):
    rid, _ = reports_db.upsert(con, "pothole", 18.5, 73.8, 0.8, 100, JPEG)
    reports_db.delete(con, rid)
    assert con.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 0


def test_old_database_is_upgraded(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(reports_db.SCHEMA)  # first version, without area_pct / severity
    old.execute("INSERT INTO reports (damage_type, latitude, longitude, confidence, first_seen, last_seen) "
                "VALUES ('pothole', 1, 1, 0.5, 'x', 'x')")
    old.commit()
    old.close()
    con = reports_db.connect(path)
    row = con.execute("SELECT severity, area_pct FROM reports").fetchone()
    assert (row[0], row[1]) == ("low", 0)


# Stage 7: GPS

def photo_with_gps(lat_ref, lat, lon_ref, lon):
    deg = lambda v: (IFDRational(int(v)), IFDRational(int(v * 60 % 60)), IFDRational(round(v * 3600 % 60, 2)))
    exif = Image.Exif()
    exif[0x8825] = {1: lat_ref, 2: deg(lat), 3: lon_ref, 4: deg(lon)}
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def test_gps_read_from_photo():
    lat, lon = core.exif_gps(photo_with_gps("N", 18.5204, "E", 73.8567))
    assert lat == pytest.approx(18.5204, abs=1e-4) and lon == pytest.approx(73.8567, abs=1e-4)


def test_gps_south_and_west_are_negative():
    lat, lon = core.exif_gps(photo_with_gps("S", 33.8688, "W", 70.6693))
    assert lat < 0 and lon < 0


def test_photo_without_gps_returns_none():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG")
    assert core.exif_gps(buf.getvalue()) is None
    assert core.exif_gps(b"not an image") is None


# Severity

@pytest.mark.parametrize("pct, expected", [(0.2, "low"), (1.5, "medium"), (4.9, "medium"), (5, "high"), (40, "high")])
def test_severity_thresholds(pct, expected):
    assert core.severity_for(pct) == expected


# Stage 3: dataset preparation

def test_class_names_map_to_two_classes():
    m = prepare_dataset.map_names({0: "Pothole", 1: "D00 longitudinal crack", 2: "D40", 3: "manhole", 4: "alligator"})
    assert m == {0: 0, 1: 1, 2: 0, 4: 1}


def test_box_labels_become_polygons_and_unknown_classes_dropped(tmp_path):
    lbl = tmp_path / "a.txt"
    lbl.write_text("0 0.5 0.5 0.2 0.4\n3 0.1 0.1 0.1 0.1\n0 0.1 0.1 0.2 0.1 0.2 0.2\n")
    out = prepare_dataset.convert(lbl, {0: 0}, skip_boxes=False)
    assert len(out) == 2
    assert out[0].split()[1:] == ["0.400000", "0.300000", "0.600000", "0.300000",
                                  "0.600000", "0.700000", "0.400000", "0.700000"]
    assert prepare_dataset.convert(lbl, {0: 0}, skip_boxes=True) == ["0 0.1 0.1 0.2 0.1 0.2 0.2"]


# Stages 7 and 9: app pages

APP = str(ROOT / "streamlit_app" / "streamlit_app.py")


def run_page(page, monkeypatch, tmp_path, seed=False):
    from streamlit.testing.v1 import AppTest
    db = tmp_path / "app.db"
    if seed:
        c = reports_db.connect(db)
        reports_db.upsert(c, "pothole", 18.5204, 73.8567, 0.9, 100, JPEG, severity="high")
        reports_db.upsert(c, "crack", 18.5210, 73.8570, 0.7, 50, JPEG, severity="medium")
        c.close()
    monkeypatch.setenv("REPORTS_DB", str(db))
    monkeypatch.setattr(reports_db, "DB_PATH", db)
    core.db.clear()  # the cached connection would otherwise point at a previous test's database
    at = AppTest.from_file(APP, default_timeout=300)
    at.switch_page(page)
    return at.run()


def test_detect_page_loads_and_explains_missing_model(monkeypatch, tmp_path):
    at = run_page("app_pages/detect.py", monkeypatch, tmp_path)
    assert not at.exception
    assert at.title[0].value == "Detect road damage"
    if not core.WEIGHTS.exists():
        assert any("No detection model" in (w.proto.title or "") for w in at.warning)


def test_demo_model_is_off_by_default(monkeypatch, tmp_path):
    at = run_page("app_pages/detect.py", monkeypatch, tmp_path)
    if not core.WEIGHTS.exists():
        assert at.toggle(key="use_demo").value is False


def test_reports_page_counts_open_damage(monkeypatch, tmp_path):
    at = run_page("app_pages/reports.py", monkeypatch, tmp_path, seed=True)
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Open potholes"] == "1" and values["Open cracks"] == "1"
    assert values["High severity, open"] == "1"


def test_about_page_loads(monkeypatch, tmp_path):
    at = run_page("app_pages/about.py", monkeypatch, tmp_path)
    assert not at.exception

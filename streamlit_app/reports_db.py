"""SQLite storage for damage reports, with distance-based duplicate merging.

Shared by the Streamlit app now and the FastAPI backend later.
"""
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# REPORTS_DB overrides the location, e.g. a persistent disk on the host
DB_PATH = Path(os.environ.get("REPORTS_DB") or Path(__file__).resolve().parents[1] / "reports.db")
EARTH_R = 6_371_000  # metres
STATUSES = ["open", "in repair", "fixed"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    damage_type   TEXT    NOT NULL,
    latitude      REAL    NOT NULL,
    longitude     REAL    NOT NULL,
    confidence    REAL    NOT NULL,
    mask_area_px  INTEGER NOT NULL DEFAULT 0,
    image_jpeg    BLOB,
    times_seen    INTEGER NOT NULL DEFAULT 1,
    first_seen    TEXT    NOT NULL,
    last_seen     TEXT    NOT NULL,
    status        TEXT    NOT NULL DEFAULT 'open'
);
CREATE INDEX IF NOT EXISTS idx_reports_geo ON reports (damage_type, latitude, longitude);
"""
# columns added after the first version; added in place to existing databases
MIGRATIONS = {"area_pct": "REAL NOT NULL DEFAULT 0", "severity": "TEXT NOT NULL DEFAULT 'low'"}


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    have = {r["name"] for r in con.execute("PRAGMA table_info(reports)")}
    for col, decl in MIGRATIONS.items():
        if col not in have:
            con.execute(f"ALTER TABLE reports ADD COLUMN {col} {decl}")
    con.commit()
    return con


def upsert(con: sqlite3.Connection, damage_type: str, lat: float, lon: float,
           confidence: float, mask_area_px: int, image_jpeg: bytes | None,
           radius_m: float = 10.0, area_pct: float = 0.0, severity: str = "low") -> tuple[int, bool]:
    """Save a detection. Returns (report_id, merged) - merged=True if it matched an existing report."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # cheap bounding-box prefilter, then exact distance
    dlat = radius_m / 111_320
    dlon = radius_m / (111_320 * max(math.cos(math.radians(lat)), 1e-6))
    rows = con.execute(
        "SELECT id, latitude, longitude, confidence FROM reports "
        "WHERE damage_type=? AND latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?",
        (damage_type, lat - dlat, lat + dlat, lon - dlon, lon + dlon),
    ).fetchall()
    near = [(haversine_m(lat, lon, r["latitude"], r["longitude"]), r) for r in rows]
    near = [x for x in near if x[0] <= radius_m]

    if near:
        _, r = min(near, key=lambda x: x[0])
        if confidence > r["confidence"]:  # keep the clearest photo
            con.execute(
                "UPDATE reports SET times_seen=times_seen+1, last_seen=?, confidence=?, mask_area_px=?, "
                "image_jpeg=?, area_pct=?, severity=? WHERE id=?",
                (now, confidence, mask_area_px, image_jpeg, area_pct, severity, r["id"]),
            )
        else:
            con.execute("UPDATE reports SET times_seen=times_seen+1, last_seen=? WHERE id=?", (now, r["id"]))
        con.commit()
        return r["id"], True

    cur = con.execute(
        "INSERT INTO reports (damage_type, latitude, longitude, confidence, mask_area_px, image_jpeg, "
        "first_seen, last_seen, area_pct, severity) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (damage_type, lat, lon, confidence, mask_area_px, image_jpeg, now, now, area_pct, severity),
    )
    con.commit()
    return cur.lastrowid, False


def set_status(con: sqlite3.Connection, report_id: int, status: str) -> None:
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    con.execute("UPDATE reports SET status=? WHERE id=?", (status, report_id))
    con.commit()


def delete(con: sqlite3.Connection, report_id: int) -> None:
    con.execute("DELETE FROM reports WHERE id=?", (report_id,))
    con.commit()

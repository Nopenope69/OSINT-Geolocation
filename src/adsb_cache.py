"""Step 2: Local ADS-B track cache and provider adapter."""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

from . import config


def _db_path() -> str:
    return os.path.join(config.ADSB_CACHE_DIR, "index.sqlite3")


def _init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS track_cache (
            cache_key TEXT PRIMARY KEY,
            src TEXT NOT NULL,
            start_iso TEXT NOT NULL,
            end_iso TEXT NOT NULL,
            bbox TEXT NOT NULL,
            npz_path TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _make_key(src: str, start_iso: str, end_iso: str, bbox: Tuple[float, float, float, float]) -> str:
    bbox_str = ",".join(f"{v:.4f}" for v in bbox)
    raw = f"{os.path.abspath(src) if os.path.exists(src) else src}|{start_iso}|{end_iso}|{bbox_str}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def get_or_ingest_tracks(
    src: str,
    start_iso: str,
    end_iso: str,
    bbox: Tuple[float, float, float, float],
    force_refresh: bool = False,
) -> Dict[str, object]:
    """Return a cached tracks.npz or run afg_cli adsb-ingest and cache the result."""
    key = _make_key(src, start_iso, end_iso, bbox)
    bbox_str = ",".join(f"{v:.6f}" for v in bbox)
    conn = _init_db()
    try:
        if not force_refresh:
            row = conn.execute(
                "SELECT npz_path FROM track_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if row and os.path.exists(row[0]):
                return {"tracks_path": row[0], "cache_hit": True, "cache_key": key}

        out_npz = os.path.join(config.ADSB_CACHE_DIR, f"tracks_{key}.npz")
        cmd = [
            sys.executable,
            config.AFG_CLI_PATH,
            "adsb-ingest",
            "--src", src,
            "--start", start_iso,
            "--end", end_iso,
            "--bbox", bbox_str,
            "--out", out_npz,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not os.path.exists(out_npz):
            raise RuntimeError(f"adsb-ingest failed: {res.stderr.strip() or res.stdout.strip()}")

        conn.execute(
            """
            INSERT OR REPLACE INTO track_cache (cache_key, src, start_iso, end_iso, bbox, npz_path, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (key, src, start_iso, end_iso, bbox_str, out_npz, time.time()),
        )
        conn.commit()
        return {"tracks_path": out_npz, "cache_hit": False, "cache_key": key}
    finally:
        conn.close()


def extract_flight_tracks_geojson(tracks_npz: str, hex_codes: Optional[List[str]] = None) -> Dict[str, object]:
    """Convert selected flights from tracks.npz into GeoJSON FeatureCollection for MapLibre."""
    import numpy as np
    from afg.tracks import Flights  # noqa: E402

    fl = Flights(tracks_npz)
    wanted = {h.lower() for h in hex_codes if h} if hex_codes else None
    features = []
    for fid in range(fl.nflights):
        hx = str(fl.hex[fid]).lower()
        callsign = fl.label(fid)
        if wanted is not None and hx not in wanted and callsign.lower() not in wanted:
            continue
        mask = fl.fid == fid
        if not np.any(mask):
            continue
        order = np.argsort(fl.t[mask])
        lat = fl.lat[mask][order]
        lon = fl.lon[mask][order]
        alt = fl.h[mask][order]
        if len(lat) < 2:
            continue
        coords = [[float(lo), float(la)] for la, lo in zip(lat, lon)]
        features.append({
            "type": "Feature",
            "properties": {
                "hex": hx,
                "label": callsign,
                "type": str(fl.type[fid]),
                "min_alt_m": float(np.nanmin(alt)),
                "max_alt_m": float(np.nanmax(alt)),
            },
            "geometry": {
                "type": "LineString",
                "coordinates": coords,
            },
        })
    return {"type": "FeatureCollection", "features": features}

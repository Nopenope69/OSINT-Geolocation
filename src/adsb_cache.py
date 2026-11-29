"""Step 2: Local ADS-B track cache and provider adapter."""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

from . import config, timeutil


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


_KEY_LOCKS: Dict[str, threading.Lock] = {}
_KEY_LOCKS_GUARD = threading.Lock()


def _key_lock(key: str) -> threading.Lock:
    with _KEY_LOCKS_GUARD:
        return _KEY_LOCKS.setdefault(key, threading.Lock())


def _src_fingerprint(src: str) -> str:
    """Path plus modification stamp, so edited or added trace files invalidate the cache entry."""
    if not os.path.exists(src):
        return src
    st = os.stat(src)
    return f"{os.path.abspath(src)}@{int(st.st_mtime)}:{st.st_size if os.path.isfile(src) else ''}"


def _canonical_time(value: str) -> str:
    # "...Z", "+00:00" and unix seconds for the same instant must share a cache entry
    try:
        return timeutil.to_iso_z(timeutil.parse_user_time(value, "UTC"))
    except ValueError:
        return value


def _make_key(srcs: Sequence[str], start_iso: str, end_iso: str, bbox: Tuple[float, float, float, float],
              qnh_hpa: float = 1013.25, geoid_n: float = 0.0) -> str:
    bbox_str = ",".join(f"{v:.4f}" for v in bbox)
    src_part = ";".join(_src_fingerprint(s) for s in srcs)
    raw = f"{src_part}|{_canonical_time(start_iso)}|{_canonical_time(end_iso)}|{bbox_str}|{qnh_hpa:.1f}|{geoid_n:.1f}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def get_or_ingest_tracks(
    src: Union[str, Sequence[str]],
    start_iso: str,
    end_iso: str,
    bbox: Tuple[float, float, float, float],
    force_refresh: bool = False,
    qnh_hpa: Optional[float] = None,
    geoid_n: Optional[float] = None,
) -> Dict[str, object]:
    """Return a cached tracks.npz or run afg_cli adsb-ingest and cache the result.

    qnh_hpa corrects pressure altitudes, geoid_n converts geometric (ellipsoid) altitudes to MSL.
    """
    qnh = 1013.25 if qnh_hpa is None else float(qnh_hpa)
    gn = 0.0 if geoid_n is None else float(geoid_n)
    srcs = [src] if isinstance(src, str) else list(src)
    fmt = "opensky" if any(s.lower().endswith(".csv") and _looks_opensky(s) for s in srcs) else (
        "generic" if all(s.lower().endswith(".csv") for s in srcs) else "readsb")
    key = _make_key(srcs, start_iso, end_iso, bbox, qnh, gn)
    bbox_str = ",".join(f"{v:.6f}" for v in bbox)
    with _key_lock(key):  # two jobs with the same inputs must not write the same .npz at once
        conn = _init_db()
        try:
            if not force_refresh:
                row = conn.execute(
                    "SELECT npz_path FROM track_cache WHERE cache_key = ?", (key,)
                ).fetchone()
                if row and os.path.exists(row[0]):
                    return {"tracks_path": row[0], "cache_hit": True, "cache_key": key, "format": fmt,
                            "qnh_hpa": qnh, "geoid_n_m": gn}

            out_npz = os.path.join(config.ADSB_CACHE_DIR, f"tracks_{key}.npz")
            cmd = [
                sys.executable,
                config.AFG_CLI_PATH,
                "adsb-ingest",
                "--src", *srcs,
                "--format", fmt,
                "--start", start_iso,
                "--end", end_iso,
                "--bbox", bbox_str,
                "--qnh", f"{qnh:.2f}",
                "--geoid-n", f"{gn:.2f}",
                "--out", out_npz,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False,
                                 timeout=config.SUBPROCESS_TIMEOUT_S)
            if res.returncode != 0 or not os.path.exists(out_npz):
                raise RuntimeError(f"adsb-ingest failed: {res.stderr.strip() or res.stdout.strip()}")

            conn.execute(
                """
                INSERT OR REPLACE INTO track_cache (cache_key, src, start_iso, end_iso, bbox, npz_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, ";".join(srcs), start_iso, end_iso, bbox_str, out_npz, time.time()),
            )
            conn.commit()
            return {"tracks_path": out_npz, "cache_hit": False, "cache_key": key, "format": fmt,
                    "qnh_hpa": qnh, "geoid_n_m": gn}
        finally:
            conn.close()


def _looks_opensky(path: str) -> bool:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            header = fh.readline().lower()
    except OSError:
        return False
    return "icao24" in header and "baroaltitude" in header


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

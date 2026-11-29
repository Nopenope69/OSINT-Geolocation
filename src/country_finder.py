"""Country-wide hotspot discovery using multi-flyover ΔT spatial-temporal intersections."""
import math
from typing import Dict, List, Tuple

import numpy as np

from . import config  # noqa: F401
from afg.tracks import Flights  # noqa: E402

COUNTRY_BBOXES: Dict[str, Tuple[float, float, float, float]] = {
    "india": (6.5, 35.7, 68.0, 97.5),
    "us": (24.5, 49.5, -125.0, -66.5),
    "uk": (49.8, 60.9, -8.6, 1.8),
    "germany": (47.2, 55.1, 5.8, 15.1),
    "france": (41.3, 51.1, -5.2, 9.6),
    "japan": (24.0, 45.6, 122.9, 153.9),
}


def get_country_bbox(country: str) -> Tuple[float, float, float, float]:
    key = country.strip().lower()
    if key not in COUNTRY_BBOXES:
        raise ValueError(f"Unsupported country '{country}'. Supported: {', '.join(COUNTRY_BBOXES)}")
    return COUNTRY_BBOXES[key]


def find_candidate_hotspots(
    tracks_npz: str,
    events: List[Dict],
    max_hotspots: int = 5,
    pad_deg: float = 0.35,
    cell_deg: float = 0.25,
) -> List[Dict]:
    """Find ~70km x 70km hotspot bounding boxes anywhere in a country-scale tracks.npz.

    Uses the fixed time offset ΔT = t_cpa2 - t_cpa1 between two flyovers (adjusted for
    differential sound travel time (d2 - d1)/c) and their speed windows to locate all
    geographic cells where matching aircraft crossed ΔT seconds apart.
    """
    if len(events) < 2:
        raise ValueError("Country-wide search requires at least 2 detected Doppler flyovers (to lock ΔT).")

    e1, e2 = events[0], events[1]
    c1, c2 = e1["constraints"], e2["constraints"]
    d1 = float((e1.get("fit") or {}).get("d") or 0.0)
    d2 = float((e2.get("fit") or {}).get("d") or 0.0)
    prop_shift_s = (d2 - d1) / 343.0 if (d1 > 0 and d2 > 0) else 0.0
    dt_target = float(c2["t_rec"] - c1["t_rec"]) - prop_shift_s
    dt_tol = float(c1.get("t_tol", 8.0) + c2.get("t_tol", 8.0) + 50.0)

    fl = Flights(tracks_npz)
    v1_min, v1_max = float(c1["v_min"]), float(c1["v_max"])
    v2_min, v2_max = float(c2["v_min"]), float(c2["v_max"])

    # Pre-index Event-1-compatible samples into coarse spatial cells
    e1_cells: Dict[Tuple[int, int], List[Tuple[int, float, float, float]]] = {}
    fids_e2: List[int] = []

    for fid in range(fl.nflights):
        m = fl.fid == fid
        if not np.any(m):
            continue
        gs = fl.gs[m]
        finite_gs = gs[np.isfinite(gs)]
        if finite_gs.size == 0:
            continue
        med_gs = float(np.median(finite_gs))

        is_e1 = v1_min <= med_gs <= v1_max
        is_e2 = v2_min <= med_gs <= v2_max
        if not (is_e1 or is_e2):
            continue

        if is_e2:
            fids_e2.append(fid)

        if is_e1:
            t_arr = fl.t[m]
            lat_arr = fl.lat[m]
            lon_arr = fl.lon[m]
            # Subsample to ~10s steps for fast coarse indexing
            order = np.argsort(t_arr)
            t_arr, lat_arr, lon_arr = t_arr[order], lat_arr[order], lon_arr[order]
            last_t = -1e18
            for ti, la, lo in zip(t_arr, lat_arr, lon_arr):
                if ti - last_t < 10.0:
                    continue
                last_t = float(ti)
                key = (int(math.floor(la / cell_deg)), int(math.floor(lo / cell_deg)))
                e1_cells.setdefault(key, []).append((fid, float(ti), float(la), float(lo)))

    # Match Event-2 flights against Event-1 cells shifted by ΔT
    # Best (lowest ΔT error) hit per ~0.1° cell. Keeping the first one seen would let a poor early
    # match shadow a much better one in the same cell.
    best_by_cell: Dict[Tuple[float, float], Dict] = {}

    for fid2 in fids_e2:
        m2 = fl.fid == fid2
        t2_arr = fl.t[m2]
        lat2_arr = fl.lat[m2]
        lon2_arr = fl.lon[m2]
        order = np.argsort(t2_arr)
        t2_arr, lat2_arr, lon2_arr = t2_arr[order], lat2_arr[order], lon2_arr[order]

        last_t = -1e18
        for t2, la2, lo2 in zip(t2_arr, lat2_arr, lon2_arr):
            if t2 - last_t < 10.0:
                continue
            last_t = float(t2)
            cy = int(math.floor(la2 / cell_deg))
            cx = int(math.floor(lo2 / cell_deg))

            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for fid1, t1, la1, lo1 in e1_cells.get((cy + dy, cx + dx), ()):
                        if fid1 == fid2:
                            continue
                        err_dt = abs((t2 - t1) - dt_target)
                        if err_dt <= dt_tol:
                            mid_lat = 0.5 * (la1 + la2)
                            mid_lon = 0.5 * (lo1 + lo2)
                            hkey = (round(mid_lat, 1), round(mid_lon, 1))
                            prev = best_by_cell.get(hkey)
                            if prev is None or err_dt < prev["dt_err_s"]:
                                best_by_cell[hkey] = {
                                    "center_lat": mid_lat,
                                    "center_lon": mid_lon,
                                    "bbox": (
                                        mid_lat - pad_deg,
                                        mid_lat + pad_deg,
                                        mid_lon - pad_deg,
                                        mid_lon + pad_deg,
                                    ),
                                    "dt_err_s": float(err_dt),
                                    "fid1": fid1,
                                    "fid2": fid2,
                                    "t_unix": float(t1),
                                }

    hits = list(best_by_cell.values())
    hits.sort(key=lambda h: h["dt_err_s"])
    # Deduplicate overlapping hotspots (>0.4 deg apart)
    clustered: List[Dict] = []
    for h in hits:
        if all(
            math.hypot(h["center_lat"] - c["center_lat"], h["center_lon"] - c["center_lon"]) > 0.4
            for c in clustered
        ):
            clustered.append(h)
            if len(clustered) >= max_hotspots:
                break

    return clustered

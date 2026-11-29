"""ADS-B coverage intelligence and final confidence assessment."""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import config  # noqa: F401
from afg.tracks import Flights  # noqa: E402

Bbox = Tuple[float, float, float, float]


def assess_region_coverage(
    tracks_npz: str,
    bbox: Bbox,
    t0_unix: Optional[float] = None,
    t1_unix: Optional[float] = None,
) -> Dict[str, Any]:
    """Measure ADS-B track density, continuity, altitude distribution, and gaps in a candidate region."""
    fl = Flights(tracks_npz)
    lat0, lat1, lon0, lon1 = bbox
    mid_lat = 0.5 * (lat0 + lat1)
    area_km2 = max(
        1.0,
        (lat1 - lat0) * 111.0 * (lon1 - lon0) * 111.0 * max(0.1, math.cos(math.radians(mid_lat))),
    )

    in_box = (fl.lat >= lat0) & (fl.lat <= lat1) & (fl.lon >= lon0) & (fl.lon <= lon1)
    if t0_unix is not None and t1_unix is not None:
        in_box &= (fl.t >= t0_unix) & (fl.t <= t1_unix)

    fids = np.unique(fl.fid[in_box])
    n_tracks = int(fids.size)
    gaps: List[float] = []
    alts: List[float] = []
    usable = 0
    cells = set()

    for fid in fids:
        m = in_box & (fl.fid == fid)
        ts = np.sort(fl.t[m])
        if ts.size >= 5 and (ts[-1] - ts[0]) >= 20.0:
            usable += 1
        if ts.size >= 2:
            dt_arr = np.diff(ts)
            gaps.extend(float(g) for g in dt_arr[dt_arr > 0])
        alt_m = fl.h[m]
        finite_alt = alt_m[np.isfinite(alt_m)]
        if finite_alt.size:
            alts.extend(float(a) for a in finite_alt)
        for la, lo in zip(fl.lat[m][::5], fl.lon[m][::5]):
            cells.add((round(float(la), 1), round(float(lo), 1)))

    total_cells = max(1, int(math.ceil((lat1 - lat0) / 0.1) * math.ceil((lon1 - lon0) / 0.1)))
    geo_spread = min(1.0, len(cells) / total_cells)

    alt_arr = np.array(alts, dtype=float) if alts else np.array([], dtype=float)
    low_alt_frac = float(np.mean(alt_arr < 1500.0)) if alt_arr.size else 0.0
    alt_dist = {
        "low_lt_1500m": int(np.sum(alt_arr < 1500.0)) if alt_arr.size else 0,
        "mid_1500_5000m": int(np.sum((alt_arr >= 1500.0) & (alt_arr <= 5000.0))) if alt_arr.size else 0,
        "high_gt_5000m": int(np.sum(alt_arr > 5000.0)) if alt_arr.size else 0,
    }

    max_gap_s = round(max(gaps), 1) if gaps else None
    median_gap_s = round(float(np.median(gaps)), 1) if gaps else None
    density = round(n_tracks / (area_km2 / 100.0), 3)

    reasons: List[str] = []
    if n_tracks < 2 or usable < 2:
        tier = "weak"
        reasons.append(f"only {usable} usable aircraft track(s) in candidate region")
    elif (max_gap_s is not None and max_gap_s > 60.0) or geo_spread < 0.15:
        tier = "moderate"
        if max_gap_s is not None and max_gap_s > 60.0:
            reasons.append(f"max observation gap is {max_gap_s:.0f} s")
        if geo_spread < 0.15:
            reasons.append("sparse spatial coverage across the search grid")
    else:
        tier = "good"

    if low_alt_frac < 0.05 and n_tracks > 0:
        reasons.append("very few low-altitude (<1500 m) ADS-B samples; low GA/propeller flights may be missing")

    return {
        "track_count": n_tracks,
        "usable_tracks": usable,
        "area_km2": round(area_km2, 1),
        "density_per_100km2": density,
        "max_gap_s": max_gap_s,
        "median_gap_s": median_gap_s,
        "low_alt_fraction": round(low_alt_frac, 3),
        "altitude_distribution": alt_dist,
        "geographic_spread": round(geo_spread, 3),
        "coverage_tier": tier,
        "notes": reasons,
    }


def assess_confidence(
    result: Dict[str, Any],
    coverage: Dict[str, Any],
    atmo_profile: Optional[Dict[str, Any]],
    terrain_info: Optional[Dict[str, Any]],
    n_events: int,
    single_event_mode: bool = False,
) -> Dict[str, Any]:
    """Compute an honest final confidence assessment incorporating ADS-B coverage and geometry."""
    verdict = str(result.get("verdict") or "")
    best = result.get("best") or {}
    tc = best.get("trace_check") or {}
    radius = float(result.get("region_max_radius_m") or 0.0)
    reasons: List[str] = []

    is_strip = single_event_mode or ("STRIP" in verdict) or ("AMBIGUOUS" in verdict) or radius > 2500.0
    geometry = "strip_or_ambiguous" if is_strip else "point"
    if single_event_mode:
        reasons.append("single-flyover mode: a straight pass is mirror-symmetric and may only constrain a strip")
    if "STRIP" in verdict or "AMBIGUOUS" in verdict:
        reasons.append(f"scoring verdict indicates ambiguity ({verdict})")
    if tc.get("consistent") is False:
        reasons.append("matched aircraft trajectory is inconsistent with the traced acoustic curve")
    if coverage.get("coverage_tier") == "weak":
        reasons.append("ADS-B coverage in this region is weak; missing aircraft cannot be ruled out")
    elif coverage.get("coverage_tier") == "moderate":
        reasons.append("ADS-B coverage has gaps or limited spatial spread")
    if atmo_profile and atmo_profile.get("profile_quality") == "fallback":
        reasons.append("upper-air/radiosonde data unavailable; used fallback atmospheric profile")
    if terrain_info and terrain_info.get("obstruction_fraction", 0.0) > 0.35:
        reasons.append("significant terrain horizon obstruction along acoustic paths")

    if tc.get("consistent") is False or "NO CONSISTENT" in verdict:
        level = "low"
    elif is_strip or coverage.get("coverage_tier") == "weak":
        level = "low" if (is_strip and coverage.get("coverage_tier") == "weak") else "medium"
    elif n_events >= 2 and coverage.get("coverage_tier") == "good" and radius <= 800.0:
        level = "high"
    else:
        level = "medium"

    return {
        "level": level,
        "geometry": geometry,
        "reasons": reasons or ["strong multi-event match with consistent trace and good ADS-B coverage"],
    }

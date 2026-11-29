"""Step 3: Pre-cached Copernicus 30m DEM (and optional non-commercial FABDEM) + terrain screening."""
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import config  # noqa: F401
from afg.dem import fetch_copernicus  # noqa: E402
from afg.tracks import Flights  # noqa: E402


def _find_fabdem_tiles(bbox: Tuple[float, float, float, float]) -> List[str]:
    """Return local FABDEM GeoTIFFs only when explicitly enabled for non-commercial use."""
    if os.environ.get("OSINT_ALLOW_NONCOMMERCIAL_FABDEM") != "1":
        return []
    fab_dir = os.path.join(config.DEM_CACHE_DIR, "fabdem")
    if not os.path.isdir(fab_dir):
        return []
    return [
        os.path.join(fab_dir, f)
        for f in sorted(os.listdir(fab_dir))
        if f.lower().endswith((".tif", ".tiff"))
    ]


def prepare_elevation(
    bbox: Tuple[float, float, float, float],
    default_elev_m: float = 250.0,
    allow_download: bool = False,
) -> Dict[str, Any]:
    """Return DEM GeoTIFF paths if rasterio + tiles are available, otherwise fallback to constant elevation."""
    try:
        import rasterio  # noqa: F401
        has_rasterio = True
    except ImportError:
        has_rasterio = False

    if not has_rasterio:
        return {
            "mode": "constant_fallback",
            "dem_paths": [],
            "ground_elev_m": float(default_elev_m),
            "datum": "constant",
            "note": f"rasterio not installed (pip install rasterio); using constant ground elevation {default_elev_m:.0f} m.",
        }

    fab_paths = _find_fabdem_tiles(bbox)
    if fab_paths:
        return {
            "mode": "fabdem_30m",
            "dem_paths": fab_paths,
            "ground_elev_m": None,
            "datum": "EGM2008_MSL_bare_earth",
            "note": f"Loaded {len(fab_paths)} cached FABDEM bare-earth tile(s) (non-commercial license).",
        }

    if not allow_download:
        return {
            "mode": "constant_fallback",
            "dem_paths": [],
            "ground_elev_m": float(default_elev_m),
            "datum": "constant",
            "note": f"terrain download disabled; using constant ground elevation {default_elev_m:.0f} m.",
        }

    try:
        paths: List[str] = fetch_copernicus(bbox, config.DEM_CACHE_DIR)
        if paths:
            return {
                "mode": "copernicus_30m",
                "dem_paths": paths,
                "ground_elev_m": None,
                "datum": "EGM2008_MSL",
                "note": f"Loaded {len(paths)} cached Copernicus GLO-30 tile(s) (EGM2008 MSL).",
            }
    except Exception as exc:
        return {
            "mode": "constant_fallback",
            "dem_paths": [],
            "ground_elev_m": float(default_elev_m),
            "datum": "constant",
            "note": f"Copernicus DEM fetch failed ({exc}); using constant ground elevation.",
        }

    return {
        "mode": "constant_fallback",
        "dem_paths": [],
        "ground_elev_m": float(default_elev_m),
        "datum": "constant",
        "note": "No land DEM tiles in bbox (ocean?); using constant ground elevation.",
    }


def _sample_dem(dem_paths: List[str], pts_lonlat: List[Tuple[float, float]]) -> List[Optional[float]]:
    import rasterio  # type: ignore

    out: List[Optional[float]] = [None] * len(pts_lonlat)
    for path in dem_paths:
        with rasterio.open(path) as ds:
            b = ds.bounds
            for i, (lon, lat) in enumerate(pts_lonlat):
                if out[i] is not None:
                    continue
                if b.left <= lon <= b.right and b.bottom <= lat <= b.top:
                    val = float(next(ds.sample([(lon, lat)]))[0])
                    if ds.nodata is None or val != ds.nodata:
                        out[i] = val
    return out


def analyze_terrain(
    dem_info: Dict[str, Any],
    lat: float,
    lon: float,
    tracks_npz: Optional[str] = None,
    matched_flights: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate local elevation, terrain relief, and acoustic path obstruction (soft likelihood)."""
    paths = dem_info.get("dem_paths") or []
    if not paths:
        return {
            "model": dem_info.get("mode", "constant_fallback"),
            "datum": dem_info.get("datum", "constant"),
            "site_elev_m": dem_info.get("ground_elev_m"),
            "relief_m": 0.0,
            "obstruction_fraction": 0.0,
            "likelihood_factor": 1.0,
            "notes": ["constant elevation model; terrain horizon screening skipped"],
        }

    try:
        ring = [(lon, lat)] + [
            (lon + dl, lat + da)
            for da, dl in ((0.009, 0.0), (-0.009, 0.0), (0.0, 0.009), (0.0, -0.009))
        ]
        vals = [v for v in _sample_dem(paths, ring) if v is not None]
        site_elev = vals[0] if vals else None
        relief = (max(vals) - min(vals)) if len(vals) >= 2 else 0.0
    except Exception:  # noqa: BLE001
        return {
            "model": dem_info.get("mode"),
            "datum": dem_info.get("datum"),
            "site_elev_m": None,
            "relief_m": 0.0,
            "obstruction_fraction": 0.0,
            "likelihood_factor": 1.0,
            "notes": ["DEM sampling unavailable"],
        }

    obs_frac = 0.0
    notes: List[str] = []
    if tracks_npz and matched_flights and site_elev is not None:
        try:
            fl = Flights(tracks_npz)
            wanted = {f.lower() for f in matched_flights if f}
            rays_checked = 0
            rays_blocked = 0
            for fid in range(fl.nflights):
                if str(fl.hex[fid]).lower() not in wanted and fl.label(fid).lower() not in wanted:
                    continue
                m = fl.fid == fid
                idxs = np.where(m)[0][::max(1, int(np.sum(m)) // 5)]
                for idx in idxs:
                    ac_lat, ac_lon, ac_alt = float(fl.lat[idx]), float(fl.lon[idx]), float(fl.h[idx])
                    if not np.isfinite(ac_alt):
                        continue
                    rays_checked += 1
                    mid_pts = [
                        (lon + t * (ac_lon - lon), lat + t * (ac_lat - lat))
                        for t in (0.25, 0.5, 0.75)
                    ]
                    m_elevs = _sample_dem(paths, mid_pts)
                    for t, me in zip((0.25, 0.5, 0.75), m_elevs):
                        if me is not None and me > (site_elev + 2.0 + t * (ac_alt - site_elev - 2.0)):
                            rays_blocked += 1
                            break
            if rays_checked > 0:
                obs_frac = round(rays_blocked / rays_checked, 3)
                if obs_frac > 0.25:
                    notes.append(f"{obs_frac:.0%} of sampled acoustic paths intersect terrain horizon (attenuated, not excluded)")
        except Exception:  # noqa: BLE001
            pass

    if relief > 150.0:
        notes.append(f"hilly terrain around candidate ({relief:.0f} m relief within 1 km)")

    return {
        "model": dem_info.get("mode"),
        "datum": dem_info.get("datum"),
        "site_elev_m": round(site_elev, 1) if site_elev is not None else None,
        "relief_m": round(relief, 1),
        "obstruction_fraction": obs_frac,
        "likelihood_factor": round(max(0.4, 1.0 - 0.5 * obs_frac), 3),
        "notes": notes,
    }

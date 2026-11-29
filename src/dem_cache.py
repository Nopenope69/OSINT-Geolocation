"""Step 3: Pre-cached Copernicus 30m DEM elevation adapter with constant fallback."""
from typing import Any, Dict, List, Tuple

from . import config  # noqa: F401
from afg.dem import fetch_copernicus  # noqa: E402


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

    if not has_rasterio or not allow_download:
        why = "rasterio not installed (pip install rasterio)" if not has_rasterio else "terrain download disabled"
        return {
            "mode": "constant_fallback",
            "dem_paths": [],
            "ground_elev_m": float(default_elev_m),
            "note": f"{why}; using constant ground elevation {default_elev_m:.0f} m.",
        }

    try:
        paths: List[str] = fetch_copernicus(bbox, config.DEM_CACHE_DIR)
        if paths:
            return {
                "mode": "copernicus_30m",
                "dem_paths": paths,
                "ground_elev_m": None,
                "note": f"Loaded {len(paths)} cached Copernicus 30m tile(s).",
            }
    except Exception as exc:
        return {
            "mode": "constant_fallback",
            "dem_paths": [],
            "ground_elev_m": float(default_elev_m),
            "note": f"Copernicus DEM fetch failed ({exc}); using constant ground elevation.",
        }

    return {
        "mode": "constant_fallback",
        "dem_paths": [],
        "ground_elev_m": float(default_elev_m),
        "note": "No land DEM tiles in bbox (ocean?); using constant ground elevation.",
    }

"""Modular ADS-B provider abstraction supporting adsb.lol, OpenSky Trino, and local files."""
import csv
import datetime as dt
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import adsb_fetch, config

Bbox = Tuple[float, float, float, float]
Progress = Callable[[str], None]


class ProviderError(RuntimeError):
    pass


def list_providers() -> List[Dict[str, Any]]:
    """Return available ADS-B providers and their configuration status."""
    has_opensky = bool(os.environ.get("OPENSKY_TRINO_USER") or os.environ.get("OPENSKY_USERNAME"))
    try:
        import pyopensky  # noqa: F401
        has_pyopensky = True
    except ImportError:
        has_pyopensky = False
    return [
        {"id": "adsblol", "name": "adsb.lol open archive", "automatic": True, "available": True},
        {"id": "opensky_trino", "name": "OpenSky Network Trino", "automatic": True,
         "available": has_opensky and has_pyopensky,
         "note": "Requires pyopensky and authorized OpenSky Trino credentials"},
        {"id": "local", "name": "Local readsb / OpenSky CSV / generic CSV", "automatic": False, "available": True},
    ]


def _fetch_opensky_trino(
    t0: dt.datetime,
    t1: dt.datetime,
    bbox: Bbox,
    progress: Optional[Progress] = None,
) -> Tuple[List[str], List[str]]:
    """Query OpenSky Trino via pyopensky when authorized credentials are available."""
    try:
        from pyopensky.trino import Trino  # type: ignore
    except ImportError as exc:
        raise ProviderError("OpenSky Trino requires `pip install pyopensky` and authorized Trino credentials.") from exc

    lat0, lat1, lon0, lon1 = bbox
    t0_s = t0.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    t1_s = t1.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    out_dir = os.path.join(config.ADSB_RAW_DIR, "opensky_trino")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"osky_{t0:%Y%m%dT%H%M}_{t1:%Y%m%dT%H%M}_{lat0:.2f}_{lat1:.2f}_{lon0:.2f}_{lon1:.2f}.csv"
    out_csv = os.path.join(out_dir, tag)
    if os.path.exists(out_csv) and os.path.getsize(out_csv) > 0:
        if progress:
            progress("Using cached OpenSky Trino extract.")
        return [out_csv], []

    if progress:
        progress("Querying OpenSky Trino historical state vectors...")
    trino = Trino()
    query = (
        "SELECT time, icao24, lat, lon, velocity, heading, vertrate, callsign, "
        "onground, baroaltitude, geoaltitude "
        "FROM state_vectors_data4 "
        f"WHERE time >= to_unixtime(timestamp '{t0_s} UTC') "
        f"AND time <= to_unixtime(timestamp '{t1_s} UTC') "
        f"AND lat BETWEEN {lat0:.5f} AND {lat1:.5f} "
        f"AND lon BETWEEN {lon0:.5f} AND {lon1:.5f}"
    )
    df = trino.query(query)
    if df is None or len(df) == 0:
        raise ProviderError("OpenSky Trino returned no state vectors for this window/area.")

    df.to_csv(out_csv, index=False)
    return [out_csv], ["OpenSky Trino state vectors retrieved (baro + geo altitude)."]


def fetch_sources(
    provider: str,
    t0: dt.datetime,
    t1: dt.datetime,
    bbox: Bbox,
    local_src: Optional[str] = None,
    progress: Optional[Progress] = None,
) -> Dict[str, Any]:
    """Retrieve ADS-B source paths for the configured provider with provenance notes."""
    prov = (provider or "adsblol").strip().lower()
    if prov == "adsblol":
        srcs = adsb_fetch.fetch_window(t0, t1, bbox, progress=progress)
        return {
            "provider": "adsblol",
            "sources": srcs,
            "warnings": [],
            "provenance": "adsb.lol ODbL 1.0 daily readsb archive (preserves adsb_icao vs mlat flags)",
        }
    if prov == "opensky_trino":
        srcs, warns = _fetch_opensky_trino(t0, t1, bbox, progress=progress)
        return {
            "provider": "opensky_trino",
            "sources": srcs,
            "warnings": warns,
            "provenance": "OpenSky Network Trino historical state vectors",
        }
    if prov == "local":
        if not local_src or not os.path.exists(local_src):
            raise ProviderError(f"Local ADS-B path not found: {local_src}")
        return {
            "provider": "local",
            "sources": [local_src],
            "warnings": [],
            "provenance": f"Local file/directory ({os.path.basename(local_src)})",
        }
    raise ProviderError(f"Unsupported ADS-B provider: {provider}")

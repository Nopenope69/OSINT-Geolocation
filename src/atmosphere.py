"""Altitude-datum corrections for ADS-B: geoid height (EGM96) and QNH/temperature from METAR.

Why this matters (upstream precision rule 3): CPA slant distance is almost 1:1 sensitive to aircraft
altitude error near overhead.
- Geometric (GNSS) altitude is height above the WGS84 ellipsoid; MSL = HAE - N. Over India N is strongly
  negative (about -53 m at Delhi, -86 m at Bangalore, -92 m at Chennai), so leaving N = 0 puts every
  aircraft tens of metres too low.
- Pressure altitude assumes 1013.25 hPa; true altitude ~ baro + (QNH - 1013.25) x 8.3 m.

Geoid: the EGM96 5' grid bundled in src/data/egm96-5.npz (from the MIT-licensed `egm96` package,
second-difference int16 centimetres; bilinear error < 0.06 m). EGM96 and EGM2008 differ by ~1 m, far
below the effect being corrected.

METAR: historical observations from the Iowa Environmental Mesonet ASOS/METAR archive, with candidate
stations taken from the OurAirports airport list (cached on first use).
"""
import csv
import datetime as dt
import functools
import io
import math
import os
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import config, radiosonde

GEOID_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "egm96-5.npz")
AIRPORTS_URL = "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/airports.csv"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
USER_AGENT = "osint-geolocation/0.3"
INHG_TO_HPA = 33.8639


# --- Geoid ------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _geoid_grid() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(GEOID_FILE) as z:
        cm = np.cumsum(z["undulation_d2"].astype(np.int32), axis=0)
        np.cumsum(cm, axis=1, out=cm)
        return z["latitudes"].copy(), z["longitudes"].copy(), cm.astype(np.float32) / 100.0


def geoid_undulation(lat: float, lon: float) -> float:
    """EGM96 geoid height N (m) above the WGS84 ellipsoid, bilinear on the 5' grid."""
    la, lo, v = _geoid_grid()
    lon = lo[0] + (lon - lo[0]) % 360.0
    lat = min(max(lat, la[0]), la[-1])
    fi = (lat - la[0]) / (la[1] - la[0])
    fj = (lon - lo[0]) / (lo[1] - lo[0])
    i0 = min(int(math.floor(fi)), la.size - 2)
    j0 = min(int(math.floor(fj)), lo.size - 2)
    di, dj = fi - i0, fj - j0
    return float(v[i0, j0] * (1 - di) * (1 - dj) + v[i0, j0 + 1] * (1 - di) * dj
                 + v[i0 + 1, j0] * di * (1 - dj) + v[i0 + 1, j0 + 1] * di * dj)


# --- METAR ------------------------------------------------------------------------

def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def _fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


@functools.lru_cache(maxsize=1)
def _airports() -> List[Dict[str, Any]]:
    """Airports that usually issue METARs: large/medium, with a 4-letter ICAO-style code."""
    path = os.path.join(config.DATA_DIR, "ourairports.csv")
    if not os.path.exists(path) or os.path.getsize(path) < 1_000_000:
        data = _fetch(AIRPORTS_URL, timeout=120)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    out = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("type") not in ("large_airport", "medium_airport"):
                continue
            code = (r.get("icao_code") or r.get("gps_code") or "").strip().upper()
            if len(code) != 4 or not code.isalpha():
                continue
            try:
                out.append({"icao": code, "name": r.get("name", ""), "lat": float(r["latitude_deg"]),
                            "lon": float(r["longitude_deg"]), "country": r.get("iso_country", "")})
            except (KeyError, ValueError):
                continue
    return out


def nearest_airports(lat: float, lon: float, max_km: float = 200.0, limit: int = 6) -> List[Dict[str, Any]]:
    cands = []
    for a in _airports():
        if abs(a["lat"] - lat) > 3 or abs(a["lon"] - lon) > 4:
            continue
        d = _haversine_km(lat, lon, a["lat"], a["lon"])
        if d <= max_km:
            cands.append({**a, "dist_km": round(d, 1)})
    return sorted(cands, key=lambda a: a["dist_km"])[:limit]


def _iem_ids(icao: str) -> List[str]:
    # IEM files contiguous-US stations under the 3-letter id (KMCI -> MCI)
    return [icao, icao[1:]] if icao.startswith("K") and len(icao) == 4 else [icao]


def parse_iem_csv(text: str) -> List[Dict[str, Any]]:
    """Rows of station, valid (UTC), qnh_hpa, temp_c from an IEM asos.py 'onlycomma' response."""
    rows = []
    reader = csv.DictReader(io.StringIO(text))
    for r in reader:
        def num(key):
            v = (r.get(key) or "").strip()
            try:
                return float(v) if v not in ("", "M", "T") else None
            except ValueError:
                return None
        alti, mslp = num("alti"), num("mslp")
        qnh = alti * INHG_TO_HPA if alti else mslp
        temp = num("tmpc")
        if temp is None and num("tmpf") is not None:
            temp = (num("tmpf") - 32.0) * 5.0 / 9.0
        try:
            valid = dt.datetime.strptime(r["valid"].strip(), "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
        except (KeyError, ValueError):
            continue
        if qnh is None or not (900.0 <= qnh <= 1090.0):
            qnh = None
        if qnh is None and temp is None:
            continue
        rows.append({"station": r.get("station", "").strip().upper(), "valid": valid, "qnh_hpa": qnh,
                     "temp_c": temp})
    return rows


def fetch_metar(stations: List[str], t: dt.datetime, span_min: int = 90) -> List[Dict[str, Any]]:
    t0 = t - dt.timedelta(minutes=span_min)
    t1 = t + dt.timedelta(minutes=span_min)
    params = [("station", s) for s in stations] + [
        ("data", "all"), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"),
        ("year1", t0.year), ("month1", t0.month), ("day1", t0.day), ("hour1", t0.hour), ("minute1", t0.minute),
        ("year2", t1.year), ("month2", t1.month), ("day2", t1.day), ("hour2", t1.hour), ("minute2", t1.minute),
    ]
    text = _fetch(IEM_URL + "?" + urllib.parse.urlencode(params)).decode("utf-8", errors="replace")
    return parse_iem_csv(text)


def pick_observation(rows: List[Dict[str, Any]], airports: List[Dict[str, Any]], t: dt.datetime,
                     max_dt_min: float = 90.0) -> Optional[Dict[str, Any]]:
    """Nearest station first; within it the report closest in time (needs a QNH)."""
    by_id = {}
    for a in airports:
        for sid in _iem_ids(a["icao"]):
            by_id[sid] = a
    best = None
    for r in rows:
        a = by_id.get(r["station"])
        if a is None or r["qnh_hpa"] is None:
            continue
        dmin = abs((r["valid"] - t).total_seconds()) / 60.0
        if dmin > max_dt_min:
            continue
        key = (a["dist_km"], dmin)
        if best is None or key < best[0]:
            best = (key, {**r, "icao": a["icao"], "airport": a["name"], "dist_km": a["dist_km"],
                          "minutes_from_target": round(dmin, 1)})
    return best[1] if best else None


def local_conditions(
    lat: float,
    lon: float,
    t: dt.datetime,
    include_upper_air: bool = True,
) -> Dict[str, Any]:
    """Geoid height, nearest METAR QNH/temp, and vertical radiosonde/gridded atmospheric profile."""
    out: Dict[str, Any] = {
        "lat": lat, "lon": lon, "time_iso": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "geoid_n_m": round(geoid_undulation(lat, lon), 2),
        "qnh_hpa": None, "temp_c": None, "metar": None, "upper_air": None, "notes": [],
    }
    try:
        airports = nearest_airports(lat, lon)
        if not airports:
            out["notes"].append("no airport with weather reports within 200 km; QNH left at 1013.25 hPa")
        else:
            ids = [sid for a in airports for sid in _iem_ids(a["icao"])]
            obs = pick_observation(fetch_metar(ids, t), airports, t)
            if obs is None:
                out["notes"].append("no METAR within 90 min at the nearest airports ("
                                    + ", ".join(a["icao"] for a in airports[:4]) + "); QNH left at 1013.25 hPa")
            else:
                out.update(qnh_hpa=round(obs["qnh_hpa"], 1),
                           temp_c=round(obs["temp_c"], 1) if obs["temp_c"] is not None else None,
                           metar={k: (v.strftime("%Y-%m-%dT%H:%MZ") if isinstance(v, dt.datetime) else v)
                                  for k, v in obs.items()})
                if obs["dist_km"] > 80:
                    out["notes"].append(f"nearest METAR is {obs['dist_km']:.0f} km away; QNH may differ by a few hPa")
    except Exception as exc:  # noqa: BLE001 - weather is a refinement, never a reason to fail the job
        out["notes"].append(f"METAR lookup failed ({type(exc).__name__}: {exc}); QNH left at 1013.25 hPa")

    if include_upper_air:
        try:
            ua = radiosonde.build_vertical_profile(lat, lon, t, ground_temp_c=out["temp_c"])
            out["upper_air"] = ua
            out["notes"].extend(ua.get("notes") or [])
        except Exception as exc:  # noqa: BLE001
            out["notes"].append(f"upper-air profile failed ({type(exc).__name__})")
    return out

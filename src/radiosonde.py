"""Automatic radiosonde discovery (NOAA IGRA / IMD) and gridded upper-air profiles (Open-Meteo / ERA5)."""
import datetime as dt
import functools
import io
import json
import math
import os
import urllib.parse
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from . import config

ATMOS_CACHE_DIR = os.path.join(config.DATA_DIR, "atmos_cache")
os.makedirs(ATMOS_CACHE_DIR, exist_ok=True)

IGRA_STATIONS_URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-station-list.txt"
IGRA_Y2D_FMT = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-y2d/{sid}-data-beg2024.txt.zip"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
USER_AGENT = "osint-geolocation/0.3"


def _fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def sound_speed_c(temp_c: float) -> float:
    return 331.3 * math.sqrt(max(0.1, 1.0 + temp_c / 273.15))


# --- NOAA IGRA v2 station discovery & parsing ------------------------------------

def parse_igra_station_list(text: str) -> List[Dict[str, Any]]:
    stations: List[Dict[str, Any]] = []
    for line in text.splitlines():
        if len(line) < 76:
            continue
        sid = line[0:11].strip()
        try:
            lat = float(line[12:20])
            lon = float(line[21:30])
            elev = float(line[31:37])
            first_yr = int(line[72:76])
            last_yr = int(line[77:81])
        except ValueError:
            continue
        if lat < -90 or lon < -180:
            continue
        name = line[41:71].strip()
        stations.append({
            "id": sid,
            "lat": lat,
            "lon": lon,
            "elev_m": elev,
            "name": name,
            "first_year": first_yr,
            "last_year": last_yr,
        })
    return stations


@functools.lru_cache(maxsize=1)
def load_igra_stations() -> List[Dict[str, Any]]:
    cache_path = os.path.join(ATMOS_CACHE_DIR, "igra2-station-list.txt")
    if not os.path.exists(cache_path) or os.path.getsize(cache_path) < 10_000:
        data = _fetch_bytes(IGRA_STATIONS_URL, timeout=60)
        tmp = cache_path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, cache_path)
    with open(cache_path, encoding="utf-8", errors="replace") as fh:
        return parse_igra_station_list(fh.read())


def select_radiosonde_stations(
    lat: float,
    lon: float,
    t_utc: dt.datetime,
    max_km: float = 400.0,
    limit: int = 4,
) -> List[Dict[str, Any]]:
    """Rank nearby IGRA stations by distance and active-period suitability."""
    yr = t_utc.year
    cands: List[Dict[str, Any]] = []
    for st in load_igra_stations():
        if st["last_year"] < yr - 2:
            continue
        if abs(st["lat"] - lat) > 5.0 or abs(st["lon"] - lon) > 6.0:
            continue
        dist = _haversine_km(lat, lon, st["lat"], st["lon"])
        if dist <= max_km:
            cands.append({**st, "dist_km": round(dist, 1)})
    return sorted(cands, key=lambda s: (s["dist_km"], -(s["last_year"])))[:limit]


def parse_igra_sounding(text: str, target_utc: dt.datetime, max_dt_hours: float = 12.0) -> Optional[Dict[str, Any]]:
    """Parse IGRA v2 ASCII data and pick the closest valid sounding with vertical completeness."""
    best: Optional[Tuple[float, Dict[str, Any]]] = None
    cur_header: Optional[Dict[str, Any]] = None
    cur_levels: List[Dict[str, Any]] = []

    def _flush():
        nonlocal best
        if not cur_header or not cur_levels:
            return
        # Require at least 3 levels spanning >= 3000 m or pressure <= 700 hPa
        pressures = [lv["p_hpa"] for lv in cur_levels if lv["p_hpa"] is not None]
        temps = [lv["temp_c"] for lv in cur_levels if lv["temp_c"] is not None]
        if len(temps) < 3 or (pressures and min(pressures) > 750.0):
            return
        d_hr = abs((cur_header["time"] - target_utc).total_seconds()) / 3600.0
        if d_hr <= max_dt_hours:
            if best is None or d_hr < best[0]:
                best = (d_hr, {
                    "time_iso": cur_header["time"].strftime("%Y-%m-%dT%H:%MZ"),
                    "hours_from_target": round(d_hr, 2),
                    "levels": list(cur_levels),
                })

    for line in text.splitlines():
        if line.startswith("#"):
            _flush()
            cur_levels = []
            cur_header = None
            try:
                yr = int(line[13:17])
                mo = int(line[18:20])
                dy = int(line[21:23])
                hr = int(line[24:26])
                if hr == 99:
                    continue
                t = dt.datetime(yr, mo, dy, hr % 24, tzinfo=dt.timezone.utc)
                cur_header = {"time": t}
            except ValueError:
                continue
        elif cur_header is not None and len(line) >= 51:
            try:
                p_raw = int(line[9:15])
                gph_raw = int(line[16:21])
                temp_raw = int(line[22:27])
                wdir_raw = int(line[40:45])
                wspd_raw = int(line[46:51])
            except ValueError:
                continue
            p_hpa = p_raw / 100.0 if p_raw not in (-9999, -8888) else None
            gph_m = float(gph_raw) if gph_raw not in (-9999, -8888) else None
            temp_c = temp_raw / 10.0 if temp_raw not in (-9999, -8888) else None
            wdir = float(wdir_raw) if wdir_raw not in (-9999, -8888) else None
            wspd = wspd_raw / 10.0 if wspd_raw not in (-9999, -8888) else None
            if temp_c is not None:
                cur_levels.append({
                    "p_hpa": p_hpa,
                    "alt_m": gph_m,
                    "temp_c": temp_c,
                    "wind_dir_deg": wdir,
                    "wind_speed_ms": wspd,
                })
    _flush()
    return best[1] if best else None


def fetch_igra_sounding(station_id: str, t_utc: dt.datetime) -> Optional[Dict[str, Any]]:
    zip_path = os.path.join(ATMOS_CACHE_DIR, f"{station_id}_y2d.zip")
    if not os.path.exists(zip_path):
        data = _fetch_bytes(IGRA_Y2D_FMT.format(sid=station_id), timeout=45)
        tmp = zip_path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".txt")]
        if not names:
            return None
        text = zf.read(names[0]).decode("utf-8", errors="replace")
    return parse_igra_sounding(text, t_utc)


def fetch_imd_upper_air(station_id: str, t_utc: dt.datetime) -> Optional[Dict[str, Any]]:
    """Optional IMD upper-air adapter when authorized endpoint/credentials are configured."""
    url = os.environ.get("OSINT_IMD_UPPER_AIR_URL")
    if not url:
        return None
    req = urllib.request.Request(
        f"{url}?station={urllib.parse.quote(station_id)}&time={t_utc:%Y-%m-%dT%H:%M:%SZ}",
        headers={"User-Agent": USER_AGENT, "Authorization": f"Bearer {os.environ.get('OSINT_IMD_API_KEY', '')}"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


# --- Gridded atmospheric profiles (Open-Meteo / ERA5) -----------------------------

def fetch_open_meteo_profile(lat: float, lon: float, t_utc: dt.datetime) -> Optional[Dict[str, Any]]:
    """Retrieve hourly surface + pressure-level temperature and wind from Open-Meteo (zero-key)."""
    day_s = t_utc.strftime("%Y-%m-%d")
    now = dt.datetime.now(dt.timezone.utc)
    base = OPEN_METEO_ARCHIVE_URL if (now - t_utc).days > 5 else OPEN_METEO_FORECAST_URL
    hourly = ",".join([
        "temperature_2m", "surface_pressure",
        "temperature_850hPa", "temperature_700hPa", "temperature_500hPa",
        "wind_speed_850hPa", "wind_direction_850hPa",
        "wind_speed_700hPa", "wind_direction_700hPa",
        "geopotential_height_850hPa", "geopotential_height_700hPa", "geopotential_height_500hPa",
    ])
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "hourly": hourly,
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    if base == OPEN_METEO_ARCHIVE_URL:
        params["start_date"] = day_s
        params["end_date"] = day_s
    cache_key = f"om_{lat:.2f}_{lon:.2f}_{day_s}.json"
    cache_path = os.path.join(ATMOS_CACHE_DIR, cache_key)
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            payload = json.load(fh)
    else:
        raw = _fetch_bytes(base + "?" + urllib.parse.urlencode(params), timeout=25)
        payload = json.loads(raw.decode("utf-8"))
        with open(cache_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    hr_block = payload.get("hourly") or {}
    times = hr_block.get("time") or []
    target_prefix = t_utc.strftime("%Y-%m-%dT%H:00")
    if target_prefix not in times:
        if not times:
            return None
        idx = 0
    else:
        idx = times.index(target_prefix)

    def _val(key: str) -> Optional[float]:
        arr = hr_block.get(key)
        if not arr or idx >= len(arr) or arr[idx] is None:
            return None
        return float(arr[idx])

    levels = []
    for p, alt_default in ((850, 1500.0), (700, 3000.0), (500, 5500.0)):
        tc = _val(f"temperature_{p}hPa")
        if tc is not None:
            levels.append({
                "p_hpa": float(p),
                "alt_m": _val(f"geopotential_height_{p}hPa") or alt_default,
                "temp_c": tc,
                "wind_speed_ms": _val(f"wind_speed_{p}hPa"),
                "wind_dir_deg": _val(f"wind_direction_{p}hPa"),
            })
    return {
        "source": "open_meteo",
        "time_iso": times[idx] if times else target_prefix,
        "surface_temp_c": _val("temperature_2m"),
        "surface_pressure_hpa": _val("surface_pressure"),
        "levels": levels,
    }


def fetch_era5_profile(lat: float, lon: float, t_utc: dt.datetime) -> Optional[Dict[str, Any]]:
    """Optional ERA5 pressure-level fallback when cdsapi / local ERA5 cache is configured."""
    cache_dir = os.environ.get("OSINT_ERA5_CACHE_DIR")
    if not cache_dir:
        return None
    cand = os.path.join(cache_dir, f"era5_{t_utc:%Y%m%d}.json")
    if os.path.exists(cand):
        with open(cand, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def build_vertical_profile(
    lat: float,
    lon: float,
    t_utc: dt.datetime,
    ground_temp_c: Optional[float] = None,
    target_alt_m: float = 3000.0,
) -> Dict[str, Any]:
    """Build a vertical atmospheric profile from IGRA/IMD radiosondes, Open-Meteo, ERA5, and lapse fallback."""
    sources_used: List[str] = []
    notes: List[str] = []
    selected_station: Optional[Dict[str, Any]] = None
    levels: List[Dict[str, Any]] = []
    surface_temp = ground_temp_c

    # 1) Try radiosonde stations (IGRA v2, optionally IMD)
    try:
        cands = select_radiosonde_stations(lat, lon, t_utc)
        for st in cands:
            snd = fetch_imd_upper_air(st["id"], t_utc) or fetch_igra_sounding(st["id"], t_utc)
            if snd and snd.get("levels"):
                selected_station = {
                    "id": st["id"],
                    "name": st["name"],
                    "dist_km": st["dist_km"],
                    "time_iso": snd["time_iso"],
                    "hours_from_target": snd["hours_from_target"],
                }
                levels = snd["levels"]
                sources_used.append(f"IGRA:{st['id']}")
                break
        if not selected_station and cands:
            notes.append(f"no valid sounding within 12h at nearby IGRA stations ({', '.join(c['id'] for c in cands[:3])})")
    except Exception as exc:  # noqa: BLE001
        notes.append(f"radiosonde lookup unavailable ({type(exc).__name__})")

    # 2) Open-Meteo pressure levels (if radiosonde missing or to supplement)
    if not levels:
        try:
            om = fetch_open_meteo_profile(lat, lon, t_utc)
            if om and om.get("levels"):
                levels = om["levels"]
                if surface_temp is None:
                    surface_temp = om.get("surface_temp_c")
                sources_used.append("open_meteo")
        except Exception as exc:  # noqa: BLE001
            notes.append(f"Open-Meteo unavailable ({type(exc).__name__})")

    # 3) ERA5 fallback if still no upper-air levels
    if not levels:
        try:
            era = fetch_era5_profile(lat, lon, t_utc)
            if era and era.get("levels"):
                levels = era["levels"]
                sources_used.append("era5")
        except Exception as exc:  # noqa: BLE001
            notes.append(f"ERA5 unavailable ({type(exc).__name__})")

    # 4) Effective path-averaged sound speed & wind summary
    if levels:
        below = [lv for lv in levels if (lv.get("alt_m") or 0.0) <= target_alt_m + 1500.0]
        sample = below or levels[:3]
        temps = [lv["temp_c"] for lv in sample if lv.get("temp_c") is not None]
        if surface_temp is not None:
            temps = [surface_temp] + temps
        eff_temp = sum(temps) / len(temps) if temps else 15.0
        winds = [lv["wind_speed_ms"] for lv in sample if lv.get("wind_speed_ms") is not None]
        wdirs = [lv["wind_dir_deg"] for lv in sample if lv.get("wind_dir_deg") is not None]
        quality = "high" if selected_station else "medium"
        c_uncert = 0.015 if selected_station else 0.025
    else:
        t0_c = surface_temp if surface_temp is not None else 15.0
        # Standard tropospheric lapse -6.5 C/km -> midpoint at target_alt_m / 2
        eff_temp = t0_c - 6.5 * (target_alt_m / 2000.0)
        winds, wdirs = [], []
        quality = "fallback"
        c_uncert = 0.04 if surface_temp is None else 0.025
        sources_used.append("standard_lapse_fallback")
        notes.append("using standard -6.5 °C/km lapse rate fallback for upper-air sound speed")

    return {
        "effective_temp_c": round(eff_temp, 2),
        "c_eff_ms": round(sound_speed_c(eff_temp), 2),
        "c_uncert_rel": c_uncert,
        "wind_speed_ms": round(sum(winds) / len(winds), 1) if winds else None,
        "wind_dir_deg": round(sum(wdirs) / len(wdirs), 0) if wdirs else None,
        "profile_quality": quality,
        "sources_used": sources_used,
        "selected_station": selected_station,
        "n_levels": len(levels),
        "notes": notes,
    }

"""Timezone-aware time parsing and recording-time inference from media metadata."""
import datetime as dt
import re
from typing import Any, Dict, List, Optional

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover - Python < 3.9
    ZoneInfo = None
    ZoneInfoNotFoundError = Exception

UTC = dt.timezone.utc
# Timestamps before this are almost always unset camera clocks (1904/1970 epochs, factory dates).
MIN_PLAUSIBLE = dt.datetime(2005, 1, 1, tzinfo=UTC)


def get_tz(name: Optional[str]) -> dt.tzinfo:
    if not name or name.strip().upper() in ("UTC", "Z", "GMT"):
        return UTC
    if ZoneInfo is None:
        raise ValueError("timezone names need Python 3.9+; use an explicit offset like +05:30")
    try:
        return ZoneInfo(name.strip())
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown timezone '{name}'") from exc


def _parse_iso(s: str) -> dt.datetime:
    s = s.strip()
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    # +0530 -> +05:30 (QuickTime writes offsets without a colon)
    s = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", s)
    s = s.replace(" ", "T", 1) if re.match(r"^\d{4}-\d{2}-\d{2} \d", s) else s
    # Python < 3.11 fromisoformat rejects fractional seconds that are not 3 or 6 digits
    m = re.match(r"^(.*T\d{2}:\d{2}:\d{2})\.(\d+)(.*)$", s)
    if m:
        s = f"{m.group(1)}.{(m.group(2) + '000000')[:6]}{m.group(3)}"
    return dt.datetime.fromisoformat(s)


def parse_user_time(value: str, tz_name: Optional[str] = "UTC") -> dt.datetime:
    """Parse a user-entered time. Times without an offset are read in `tz_name`, never silently as UTC."""
    if value is None or not str(value).strip():
        raise ValueError("empty time")
    s = str(value).strip()
    try:
        num = float(s)
        if num > 1e11:  # milliseconds
            num /= 1000.0
        return dt.datetime.fromtimestamp(num, UTC)
    except ValueError:
        pass
    try:
        t = _parse_iso(s)
    except ValueError as exc:
        raise ValueError(f"could not parse time '{value}' (use e.g. 2026-09-08T14:30:00)") from exc
    if t.tzinfo is None:
        t = t.replace(tzinfo=get_tz(tz_name))
    return t.astimezone(UTC)


def to_iso_z(t: dt.datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- Recording time from metadata -------------------------------------------------

# Tags in rough order of trust. QuickTime creationdate carries the local offset and marks the start.
_TIME_TAGS = [
    ("com.apple.quicktime.creationdate", "start"),
    ("creation_time", "unknown"),
    ("date", "unknown"),
    ("date-eng", "unknown"),
    ("originationdate", "unknown"),
]


def _collect_tags(raw_tags: Dict[str, Any], stream_tags: List[Dict[str, Any]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for src in [raw_tags or {}] + list(stream_tags or []):
        for k, v in (src or {}).items():
            out.setdefault(str(k).lower(), str(v))
    return out


def parse_iso6709(value: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse ISO 6709 location string (e.g. '+28.6139+077.2090+215.000/') into lat/lon/alt_m."""
    if not value:
        return None
    m = re.match(r"^\s*([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)?", str(value))
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    alt_m = float(m.group(3)) if m.group(3) else None
    return {"lat": round(lat, 6), "lon": round(lon, 6), "alt_m": alt_m, "raw": str(value).strip()}


def infer_recording_time(
    raw_tags: Dict[str, Any],
    stream_tags: List[Dict[str, Any]],
    duration_s: float,
    now: Optional[dt.datetime] = None,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Guess the UTC start of a recording from container metadata and assess reliability.

    Returns {found, reliability, needs_user_time, reencoded, stripped_app, rec_start_iso,
    rec_start_tol_s, window_start_iso, window_end_iso, source, warnings, location, gps_prior}.
    """
    now = now or dt.datetime.now(UTC)
    tags = _collect_tags(raw_tags, stream_tags)
    warnings: List[str] = []
    location = tags.get("com.apple.quicktime.location.iso6709") or tags.get("location")
    gps_prior = parse_iso6709(location)

    encoder = (tags.get("encoder", "") + " " + tags.get("com.apple.quicktime.software", "")).strip()
    enc_low = encoder.lower()
    fname_low = (filename or "").lower()
    reencoded = any(tok in enc_low for tok in ("lavf", "handbrake", "libx264", "libx265", "whatsapp", "telegram"))
    stripped_app = None
    if "whatsapp" in fname_low or "wa0" in fname_low or "whatsapp" in enc_low:
        stripped_app = "WhatsApp"
        reencoded = True
    elif "telegram" in fname_low or "telegram" in enc_low:
        stripped_app = "Telegram"
        reencoded = True

    if stripped_app:
        warnings.append(f"file appears re-encoded/shared via {stripped_app}; original recording time and GPS are likely stripped")
    elif "lavf" in enc_low:
        warnings.append("file was re-encoded by ffmpeg/Lavf; its timestamp may be the export/re-encode time")
    elif reencoded:
        warnings.append(f"file was re-encoded ({encoder}); embedded timestamp may reflect export time")

    for key, meaning in _TIME_TAGS:
        val = tags.get(key)
        if not val:
            continue
        if key == "originationdate" and tags.get("originationtime"):
            val = f"{val}T{tags['originationtime']}"
        try:
            t = _parse_iso(val)
        except ValueError:
            continue
        if t.tzinfo is None:
            warnings.append(f"'{key}' has no timezone; ignored")
            continue
        t = t.astimezone(UTC)
        if t < MIN_PLAUSIBLE or t > now + dt.timedelta(days=1):
            warnings.append(f"'{key}'={val} is not a plausible recording date; ignored")
            continue

        dur = max(float(duration_s or 0.0), 0.0)
        if reencoded:
            reliability = "low"
            start = t - dt.timedelta(seconds=dur / 2.0)
            tol = dur / 2.0 + 300.0
            warnings.append("timestamp reliability is low due to re-encoding; verify or enter the true recording window")
        elif meaning == "start":
            reliability = "high"
            start, tol = t, 120.0
        else:
            reliability = "medium"
            start = t - dt.timedelta(seconds=dur / 2.0)
            tol = dur / 2.0 + 120.0
            warnings.append(f"'{key}' may mark the start or the end of the clip; tolerance ±{tol:.0f} s covers both")
        win_start = start - dt.timedelta(seconds=tol + 3600)
        win_end = start + dt.timedelta(seconds=dur + tol + 3600)
        return {
            "found": True,
            "reliability": reliability,
            "needs_user_time": reliability == "low",
            "reencoded": reencoded,
            "stripped_app": stripped_app,
            "source": key,
            "raw_value": val,
            "rec_start_iso": to_iso_z(start),
            "rec_start_tol_s": round(tol, 1),
            "window_start_iso": to_iso_z(win_start),
            "window_end_iso": to_iso_z(win_end),
            "warnings": warnings,
            "location": location,
            "gps_prior": gps_prior,
        }

    return {
        "found": False,
        "reliability": "none",
        "needs_user_time": True,
        "reencoded": reencoded,
        "stripped_app": stripped_app,
        "warnings": warnings or ["no usable timestamp in file metadata"],
        "location": location,
        "gps_prior": gps_prior,
    }

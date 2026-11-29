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


def infer_recording_time(
    raw_tags: Dict[str, Any],
    stream_tags: List[Dict[str, Any]],
    duration_s: float,
    now: Optional[dt.datetime] = None,
) -> Dict[str, Any]:
    """Guess the UTC start of a recording from container metadata.

    Returns {found, rec_start_iso, rec_start_tol_s, window_start_iso, window_end_iso, source, warnings, location}.
    Phones disagree on whether creation_time is the start or the end of a clip, so unless the tag is known
    to mark the start, the estimate is centred between the two readings with a tolerance covering both.
    """
    now = now or dt.datetime.now(UTC)
    tags = _collect_tags(raw_tags, stream_tags)
    warnings: List[str] = []
    location = tags.get("com.apple.quicktime.location.iso6709") or tags.get("location")

    encoder = tags.get("encoder", "") + " " + tags.get("com.apple.quicktime.software", "")
    if "lavf" in encoder.lower():
        warnings.append("file was re-encoded by ffmpeg/Lavf; its timestamp may be the re-encode time")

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
            # BWF origination and bare dates are local wall-clock time with no zone: unusable as UTC
            warnings.append(f"'{key}' has no timezone; ignored")
            continue
        t = t.astimezone(UTC)
        if t < MIN_PLAUSIBLE or t > now + dt.timedelta(days=1):
            warnings.append(f"'{key}'={val} is not a plausible recording date; ignored")
            continue

        dur = max(float(duration_s or 0.0), 0.0)
        if meaning == "start":
            start, tol = t, 120.0
        else:
            start = t - dt.timedelta(seconds=dur / 2.0)
            tol = dur / 2.0 + 120.0
            warnings.append(f"'{key}' may mark the start or the end of the clip; tolerance ±{tol:.0f} s covers both")
        win_start = start - dt.timedelta(seconds=tol + 3600)
        win_end = start + dt.timedelta(seconds=dur + tol + 3600)
        return {
            "found": True,
            "source": key,
            "raw_value": val,
            "rec_start_iso": to_iso_z(start),
            "rec_start_tol_s": round(tol, 1),
            "window_start_iso": to_iso_z(win_start),
            "window_end_iso": to_iso_z(win_end),
            "warnings": warnings,
            "location": location,
        }

    return {"found": False, "warnings": warnings or ["no usable timestamp in file metadata"], "location": location}

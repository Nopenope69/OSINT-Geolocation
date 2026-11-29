"""FastAPI server exposing the automated Doppler geolocation pipeline and web UI."""
import json
import os
import re
import shutil
import time
import uuid
from typing import Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import config, country_finder, timeutil, worker

app = FastAPI(title="Acoustic Fly-over Geolocation API", version="0.2.0")

if os.path.isdir(config.STATIC_DIR):
    app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

ADSB_PROVIDERS = ("adsblol", "local")
ALLOWED_PURPOSES = {
    "osint_verification": "Public / news media verification (OSINT / fact-checking)",
    "research": "Academic research, CTF, or teaching",
    "lawful_investigation": "Investigation with lawful authority or subject consent",
}
_DISALLOWED_PURPOSE_RE = re.compile(
    r"\b(private\s+person|private\s+individual|stalk(?:ing)?|my\s+ex|home\s+address|where\s+(?:does|do)\s+\w+\s+live|streamer)\b",
    re.IGNORECASE,
)


def _log_audit(entry: dict) -> None:
    os.makedirs(os.path.dirname(config.AUDIT_LOG_PATH), exist_ok=True)
    with open(config.AUDIT_LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = os.path.join(config.STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h1>Frontend not built yet</h1>")
    with open(index_path, encoding="utf-8") as fh:
        return HTMLResponse(fh.read())


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": worker.list_jobs()}


@app.post("/api/jobs/demo")
def start_demo_job(seed: int = 23):
    job = worker.submit_demo_job(seed=seed)
    return {"job_id": job["job_id"], "status": job["status"]}


def _parse_bbox(bbox: str) -> Tuple[float, float, float, float]:
    try:
        parts = [float(p.strip()) for p in bbox.split(",")]
    except ValueError:
        raise HTTPException(status_code=400, detail="bbox values must be numbers: lat_min,lat_max,lon_min,lon_max")
    if len(parts) != 4:
        raise HTTPException(status_code=400, detail="bbox must be lat_min,lat_max,lon_min,lon_max")
    lat0, lat1, lon0, lon1 = parts
    if not (-90 <= lat0 < lat1 <= 90 and -180 <= lon0 < lon1 <= 180):
        raise HTTPException(status_code=400, detail="bbox out of range, or min is not below max")
    return lat0, lat1, lon0, lon1


def _check_time(value: Optional[str], tz: str, field: str):
    if not value:
        return None
    try:
        return timeutil.parse_user_time(value, tz)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"{field}: {exc}")


@app.post("/api/jobs/upload")
async def start_upload_job(
    file: UploadFile = File(...),
    country: Optional[str] = Form(None, description="Country key (india, us, uk, germany, france, japan)"),
    bbox: Optional[str] = Form(None, description="lat_min,lat_max,lon_min,lon_max; takes priority over country"),
    start_iso: Optional[str] = Form(None, description="Search window start; optional if the file has a timestamp"),
    end_iso: Optional[str] = Form(None, description="Search window end"),
    timezone: str = Form("UTC", description="IANA zone for times entered without an offset, e.g. Asia/Kolkata"),
    adsb_provider: str = Form("adsblol", description="adsblol (automatic download) or local"),
    adsb_src: Optional[str] = Form(None, description="Local readsb traces directory or CSV path (provider=local)"),
    rec_start: Optional[str] = Form(None, description="Known recording start time"),
    rec_start_tol: Optional[float] = Form(None),
    use_metadata_time: bool = Form(True, description="Use the file's own timestamp when present"),
    temp_c: Optional[float] = Form(None),
    ground_elev_m: float = Form(250.0),
    allow_dem_download: bool = Form(True),
    auto_atmosphere: bool = Form(True, description="Geoid height + QNH/temperature from the nearest METAR"),
    qnh_hpa: Optional[float] = Form(None, description="Override QNH (hPa)"),
    use_purpose: Optional[str] = Form(None, description="Declared scope of use (osint_verification, research, lawful_investigation)"),
    purpose_note: Optional[str] = Form(None, description="Optional context for audit log"),
    win_s: float = Form(1.0, description="Spectrogram window (s)"),
    hop_s: float = Form(0.2, description="Spectrogram hop (s)"),
    fmin: float = Form(40.0, description="Minimum frequency (Hz)"),
    fmax: float = Form(400.0, description="Maximum frequency (Hz)"),
    channel: str = Form("mix", description="Audio channel: mix, left, or right"),
    tmin: Optional[float] = Form(None, description="Fit only t >= tmin (s)"),
    tmax: Optional[float] = Form(None, description="Fit only t <= tmax (s)"),
    no_monotone: bool = Form(False, description="Allow rising frequency in ridge trace"),
):
    # --- Validate everything before accepting the upload, so bad input fails fast with a 400.
    purpose_key = (use_purpose or "").strip().lower()
    if purpose_key not in ALLOWED_PURPOSES:
        raise HTTPException(
            status_code=400,
            detail="Out of scope: declare a valid use_purpose (osint_verification, research, or lawful_investigation). "
                   "Locating a private individual's home or movements is not permitted.",
        )
    if purpose_note and _DISALLOWED_PURPOSE_RE.search(purpose_note):
        raise HTTPException(
            status_code=400,
            detail="Out of scope: locating a private individual's home or movements is not permitted.",
        )
    try:
        timeutil.get_tz(timezone)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    parsed_bbox = _parse_bbox(bbox) if bbox and bbox.strip() else None
    country = (country or "").strip().lower() or None
    if parsed_bbox is None:
        if not country:
            raise HTTPException(status_code=400, detail="Choose a country or enter a custom bbox")
        try:
            country_finder.get_country_bbox(country)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    t0 = _check_time(start_iso, timezone, "start time")
    t1 = _check_time(end_iso, timezone, "end time")
    if bool(t0) != bool(t1):
        raise HTTPException(status_code=400, detail="Give both start and end of the search window, or neither")
    if t0 and t1:
        if t1 <= t0:
            raise HTTPException(status_code=400, detail="End time must be after start time")
        if (t1 - t0).total_seconds() > config.MAX_WINDOW_HOURS * 3600:
            raise HTTPException(status_code=400, detail=f"Search window is limited to {config.MAX_WINDOW_HOURS} h")
    _check_time(rec_start, timezone, "recording start")
    if not t0 and not use_metadata_time:
        raise HTTPException(status_code=400, detail="Enter a search window, or allow the file timestamp to be used")

    if qnh_hpa is not None and not (900.0 <= qnh_hpa <= 1090.0):
        raise HTTPException(status_code=400, detail="QNH must be between 900 and 1090 hPa")
    if not (0.2 <= win_s <= 5.0) or not (0.05 <= hop_s <= win_s):
        raise HTTPException(status_code=400, detail="win_s must be 0.2..5.0 s and hop_s must be 0.05..win_s")
    if not (10.0 <= fmin < fmax <= 2000.0):
        raise HTTPException(status_code=400, detail="fmin/fmax must satisfy 10 <= fmin < fmax <= 2000 Hz")
    if channel not in ("mix", "left", "right"):
        raise HTTPException(status_code=400, detail="channel must be mix, left, or right")
    if tmin is not None and tmax is not None and tmax <= tmin:
        raise HTTPException(status_code=400, detail="tmax must be greater than tmin")
    if adsb_provider not in ADSB_PROVIDERS:
        raise HTTPException(status_code=400, detail=f"adsb_provider must be one of {', '.join(ADSB_PROVIDERS)}")
    if adsb_provider == "local":
        if not adsb_src or not adsb_src.strip():
            raise HTTPException(status_code=400, detail="Enter the local ADS-B traces folder or CSV path")
        adsb_src = os.path.expanduser(adsb_src.strip())
        if not os.path.exists(adsb_src):
            raise HTTPException(status_code=400, detail=f"ADS-B path not found on the server: {adsb_src}")
    else:
        adsb_src = None

    # Each upload gets its own folder, so two files with the same name never overwrite each other.
    upload_dir = os.path.join(config.UPLOADS_DIR, uuid.uuid4().hex[:12])
    os.makedirs(upload_dir, exist_ok=True)
    safe_name = os.path.basename(file.filename or "upload.wav") or "upload.wav"
    dest = os.path.join(upload_dir, safe_name)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)

    job = worker.submit_upload_job(
        media_path=dest,
        adsb_provider=adsb_provider,
        adsb_src=adsb_src,
        start_iso=start_iso or None,
        end_iso=end_iso or None,
        bbox=parsed_bbox,
        country=country,
        rec_start=rec_start or None,
        rec_start_tol=rec_start_tol,
        temp_c=temp_c,
        ground_elev_m=ground_elev_m,
        allow_dem_download=allow_dem_download,
        tz_name=timezone,
        use_metadata_time=use_metadata_time,
        auto_atmosphere=auto_atmosphere,
        qnh_hpa=qnh_hpa,
        use_purpose=purpose_key,
        purpose_note=(purpose_note or "").strip() or None,
        win_s=win_s,
        hop_s=hop_s,
        fmin=fmin,
        fmax=fmax,
        channel=channel,
        tmin=tmin,
        tmax=tmax,
        no_monotone=no_monotone,
    )
    _log_audit({
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_id": job["job_id"],
        "use_purpose": purpose_key,
        "purpose_note": (purpose_note or "").strip() or None,
        "filename": safe_name,
        "country": country,
        "bbox": list(parsed_bbox) if parsed_bbox else None,
    })
    return {"job_id": job["job_id"], "status": job["status"]}


@app.post("/api/jobs/thunder")
async def start_thunder_job(
    file: UploadFile = File(...),
    strikes: UploadFile = File(...),
    bbox: str = Form(..., description="lat_min,lat_max,lon_min,lon_max"),
    start_iso: str = Form(..., description="Earliest possible recording start"),
    end_iso: str = Form(..., description="Latest possible recording start"),
    timezone: str = Form("UTC"),
    grid_m: float = Form(2000.0),
    temp_c: Optional[float] = Form(None),
    ground_elev_m: float = Form(250.0),
    allow_dem_download: bool = Form(True),
    use_purpose: Optional[str] = Form(None),
    purpose_note: Optional[str] = Form(None),
):
    purpose_key = (use_purpose or "").strip().lower()
    if purpose_key not in ALLOWED_PURPOSES:
        raise HTTPException(
            status_code=400,
            detail="Out of scope: declare a valid use_purpose (osint_verification, research, or lawful_investigation).",
        )
    if purpose_note and _DISALLOWED_PURPOSE_RE.search(purpose_note):
        raise HTTPException(status_code=400, detail="Out of scope: private-individual tracking is not permitted.")
    try:
        timeutil.get_tz(timezone)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    parsed_bbox = _parse_bbox(bbox)
    t0 = _check_time(start_iso, timezone, "start time")
    t1 = _check_time(end_iso, timezone, "end time")
    if t1 <= t0:
        raise HTTPException(status_code=400, detail="End time must be after start time")
    if not (200.0 <= grid_m <= 20000.0):
        raise HTTPException(status_code=400, detail="grid_m must be between 200 and 20000 m")

    upload_dir = os.path.join(config.UPLOADS_DIR, uuid.uuid4().hex[:12])
    os.makedirs(upload_dir, exist_ok=True)
    media_dest = os.path.join(upload_dir, os.path.basename(file.filename or "audio.wav") or "audio.wav")
    strikes_dest = os.path.join(upload_dir, os.path.basename(strikes.filename or "strikes.csv") or "strikes.csv")
    with open(media_dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    with open(strikes_dest, "wb") as out:
        shutil.copyfileobj(strikes.file, out)

    job = worker.submit_thunder_job(
        media_path=media_dest,
        strikes_path=strikes_dest,
        bbox=parsed_bbox,
        start_iso=start_iso,
        end_iso=end_iso,
        tz_name=timezone,
        grid_m=grid_m,
        temp_c=temp_c,
        ground_elev_m=ground_elev_m,
        allow_dem_download=allow_dem_download,
        use_purpose=purpose_key,
        purpose_note=(purpose_note or "").strip() or None,
    )
    _log_audit({
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_id": job["job_id"],
        "mode": "thunder",
        "use_purpose": purpose_key,
        "purpose_note": (purpose_note or "").strip() or None,
        "filename": os.path.basename(media_dest),
        "bbox": list(parsed_bbox),
    })
    return {"job_id": job["job_id"], "status": job["status"]}


@app.get("/api/jobs/{job_id}/report")
def get_job_report(job_id: str):
    job = worker.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    res = job.get("result") or {}
    best = res.get("best") or {}
    atmo = res.get("atmosphere") or {}
    dem = res.get("dem") or job.get("dem") or {}
    gk = job.get("gatekeeper") or {}
    ti = job.get("time_info") or {}
    lines = [
        f"# Acoustic Geolocation Report ({job_id})",
        "",
        f"- **Mode:** {job.get('mode')}",
        f"- **Status:** {job.get('status')}",
        f"- **Declared Purpose:** {(job.get('params') or {}).get('use_purpose') or 'synthetic_demo'}",
        f"- **Verdict:** {res.get('verdict', '-')}",
    ]
    if best:
        lines.extend([
            f"- **Estimated Coordinates:** {best.get('lat', 0):.5f}, {best.get('lon', 0):.5f}",
            f"- **0.9 Region Radius:** {round(res.get('region_max_radius_m') or 0)} m",
        ])
        if best.get("flight1") or best.get("flight2"):
            lines.append(f"- **Matched Flights:** {best.get('flight1', '-')} / {best.get('flight2', '-')}")
        tc = best.get("trace_check") or {}
        if tc:
            lines.append(f"- **Trace Consistency:** consistent={tc.get('consistent')}, detail={tc}")
    lines.extend([
        "",
        "## Environment & Datum",
        f"- **Elevation / DEM:** {dem.get('mode', '-')} ({dem.get('note', '-')})",
    ])
    if atmo:
        lines.append(
            f"- **Altitude Datum:** geoid N = {atmo.get('geoid_n_m', 0):+.1f} m, "
            f"QNH = {atmo.get('qnh_used_hpa', 1013.25):.1f} hPa, "
            f"temp = {atmo.get('temp_used_c')} °C"
        )
    if ti:
        lines.append(
            f"- **Time Window (UTC):** {ti.get('window_start_iso')} -> {ti.get('window_end_iso')} "
            f"(source: {ti.get('window_source')}; clock: {ti.get('rec_start_iso') or 'none'})"
        )
    lines.extend(["", "## Verification Checklist"])
    for ev in gk.get("events", []):
        lines.append(
            f"- **{ev.get('name')}** (selected={ev.get('selected')}, trend={ev.get('trend')}): "
            f"v={ev.get('v_ms')} m/s, d={ev.get('d_m')} m | notes: {', '.join(ev.get('notes') or ['none'])}"
        )
    if not gk.get("events"):
        lines.append("- No Doppler curve events (e.g. thunder or demo).")
    lines.extend(["", "## Caveats", "- Cross-check spectrogram/fit overlays and plateau region before citing coordinates."])
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/markdown")


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = worker.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/artifacts/{artifact_path:path}")
def get_artifact(job_id: str, artifact_path: str):
    job = worker.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    workdir = os.path.abspath(job["workdir"])
    target = os.path.abspath(os.path.join(workdir, artifact_path))
    if not target.startswith(workdir + os.sep) or not os.path.exists(target):
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(target)

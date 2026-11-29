"""FastAPI server exposing the automated Doppler geolocation pipeline and web UI."""
import os
import shutil
import uuid
from typing import Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import config, country_finder, timeutil, worker

app = FastAPI(title="Acoustic Fly-over Geolocation API", version="0.2.0")

if os.path.isdir(config.STATIC_DIR):
    app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")

ADSB_PROVIDERS = ("adsblol", "local")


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
    allow_dem_download: bool = Form(False),
    auto_atmosphere: bool = Form(True, description="Geoid height + QNH/temperature from the nearest METAR"),
    qnh_hpa: Optional[float] = Form(None, description="Override QNH (hPa)"),
):
    # --- Validate everything before accepting the upload, so bad input fails fast with a 400.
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
    )
    return {"job_id": job["job_id"], "status": job["status"]}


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

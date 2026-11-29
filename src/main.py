"""FastAPI server exposing the automated Doppler geolocation pipeline and web UI."""
import os
import shutil
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import config, worker

app = FastAPI(title="Acoustic Fly-over Geolocation API", version="0.1.0")

if os.path.isdir(config.STATIC_DIR):
    app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")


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


@app.post("/api/jobs/upload")
async def start_upload_job(
    file: UploadFile = File(...),
    country: Optional[str] = Form("india", description="Country key (india, us, uk, germany, france, japan)"),
    bbox: Optional[str] = Form(None, description="Optional lat_min,lat_max,lon_min,lon_max"),
    start_iso: str = Form(..., description="UTC ISO start time"),
    end_iso: str = Form(..., description="UTC ISO end time"),
    adsb_src: str = Form(..., description="Local readsb traces directory or CSV path"),
    rec_start: Optional[str] = Form(None),
    rec_start_tol: Optional[float] = Form(None),
    temp_c: Optional[float] = Form(None),
    ground_elev_m: float = Form(250.0),
    allow_dem_download: bool = Form(False),
):
    parsed_bbox = None
    if bbox and bbox.strip():
        parts = [float(p.strip()) for p in bbox.split(",")]
        if len(parts) != 4:
            raise HTTPException(status_code=400, detail="bbox must be lat_min,lat_max,lon_min,lon_max")
        parsed_bbox = (parts[0], parts[1], parts[2], parts[3])
    elif not country:
        raise HTTPException(status_code=400, detail="Provide either country or bbox")

    upload_dir = os.path.join(config.DATA_DIR, "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    safe_name = os.path.basename(file.filename or "upload.wav")
    dest = os.path.join(upload_dir, safe_name)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)

    job = worker.submit_upload_job(
        media_path=dest,
        adsb_src=adsb_src,
        start_iso=start_iso,
        end_iso=end_iso,
        bbox=parsed_bbox,
        country=country,
        rec_start=rec_start or None,
        rec_start_tol=rec_start_tol,
        temp_c=temp_c,
        ground_elev_m=ground_elev_m,
        allow_dem_download=allow_dem_download,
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

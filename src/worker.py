"""Step 4: Async background worker orchestrating the 5-stage Doppler geolocation pipeline."""
import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from . import adsb_cache, config, country_finder, dem_cache, ingest

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}


def _save_job(job: Dict[str, Any]) -> None:
    workdir = job["workdir"]
    os.makedirs(workdir, exist_ok=True)
    with open(os.path.join(workdir, "job.json"), "w", encoding="utf-8") as fh:
        json.dump(job, fh, indent=2, default=str)


def _update_job(job_id: str, **kwargs: Any) -> Dict[str, Any]:
    with _LOCK:
        job = _JOBS[job_id]
        job.update(kwargs)
        job["updated_at"] = time.time()
        _save_job(job)
        return dict(job)


def _append_log(job_id: str, msg: str) -> None:
    with _LOCK:
        job = _JOBS[job_id]
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        _save_job(job)


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        if job_id in _JOBS:
            return dict(_JOBS[job_id])
    path = os.path.join(config.JOBS_DIR, job_id, "job.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def list_jobs() -> List[Dict[str, Any]]:
    with _LOCK:
        return [dict(j) for j in sorted(_JOBS.values(), key=lambda x: -x["created_at"])]


def create_job_record(mode: str, params: Dict[str, Any]) -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    workdir = os.path.join(config.JOBS_DIR, job_id)
    os.makedirs(workdir, exist_ok=True)
    job = {
        "job_id": job_id,
        "mode": mode,
        "status": "queued",
        "stage": "queued",
        "progress_pct": 0,
        "workdir": workdir,
        "params": params,
        "logs": [],
        "metadata": None,
        "gatekeeper": None,
        "adsb": None,
        "dem": None,
        "result": None,
        "error": None,
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    with _LOCK:
        _JOBS[job_id] = job
        _save_job(job)
    return dict(job)


def _load_heatmap_points(csv_path: str) -> List[Dict[str, float]]:
    if not os.path.exists(csv_path):
        return []
    pts = []
    with open(csv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pts.append({
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "score": float(row["score"]),
            })
    return pts


def _load_plateau_points(csv_path: str) -> List[List[float]]:
    if not os.path.exists(csv_path):
        return []
    pts = []
    with open(csv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pts.append([float(row["lon"]), float(row["lat"])])
    return pts


def _run_pipeline(
    job_id: str,
    media_path: str,
    adsb_src: str,
    start_iso: str,
    end_iso: str,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    country: Optional[str] = None,
    rec_start: Optional[str] = None,
    rec_start_tol: Optional[float] = None,
    temp_c: Optional[float] = None,
    ground_elev_m: float = 250.0,
    allow_dem_download: bool = False,
    truth_observer: Optional[Dict[str, Any]] = None,
) -> None:
    workdir = _JOBS[job_id]["workdir"]
    try:
        # Stage 1: Ingestion
        _update_job(job_id, status="running", stage="ingesting", progress_pct=15)
        _append_log(job_id, f"Probing media with ffprobe: {os.path.basename(media_path)}")
        meta = ingest.probe_media(media_path)
        if not meta.has_audio:
            raise RuntimeError("Uploaded media has no audio stream.")
        wav_path = os.path.join(workdir, "normalized.wav")
        ingest.normalize_to_wav(media_path, wav_path, fs=8000)
        _update_job(job_id, metadata={
            "duration_s": meta.duration_s,
            "creation_time_utc": meta.creation_time_utc,
            "sample_rate": meta.sample_rate,
            "channels": meta.channels,
        })
        _append_log(job_id, f"Audio normalized ({meta.duration_s:.1f}s @ 8000 Hz mono).")

        # Stage 2: Gatekeeper
        _update_job(job_id, stage="gatekeeper", progress_pct=35)
        _append_log(job_id, "Running whitened spectrogram + Viterbi Doppler gatekeeper...")
        gk = ingest.run_gatekeeper(wav_path, os.path.join(workdir, "gk"), temp_c=temp_c)
        # Convert absolute paths to artifact filenames relative to job workdir
        gk_public = {
            "passed": gk["passed"],
            "reason": gk["reason"],
            "duration_s": gk["duration_s"],
            "spec_png": "gk/rec.png",
            "events": [
                {
                    **{k: v for k, v in ev.items() if k not in ("event_json", "trace_png", "fit_png")},
                    "trace_png": f"gk/{ev['name']}.png" if ev.get("trace_png") else None,
                    "fit_png": f"gk/{ev['name']}.fit.png" if ev.get("fit_png") else None,
                }
                for ev in gk.get("events", [])
            ],
        }
        _update_job(job_id, gatekeeper=gk_public)
        if not gk["passed"]:
            _append_log(job_id, f"Gatekeeper stopped job: {gk['reason']}")
            _update_job(job_id, status="failed", stage="gatekeeper_rejected", progress_pct=100, error=gk["reason"])
            return
        _append_log(job_id, gk["reason"])

        # Stage 3: ADS-B Cache / Ingest
        _update_job(job_id, stage="adsb_fetch", progress_pct=55)
        ingest_bbox = bbox if bbox is not None else country_finder.get_country_bbox(country or "india")
        _append_log(job_id, f"Checking ADS-B track cache for {start_iso}..{end_iso}...")
        adsb_info = adsb_cache.get_or_ingest_tracks(adsb_src, start_iso, end_iso, ingest_bbox)
        _update_job(job_id, adsb=adsb_info)
        _append_log(job_id, f"Tracks ready (cache_hit={adsb_info['cache_hit']}).")

        # Country-wide ΔT hotspot discovery when no explicit 50 km bbox was given
        search_bbox = bbox
        if search_bbox is None:
            _append_log(job_id, f"Scanning country '{country}' for ΔT flyover intersections...")
            loaded_events = []
            for ep in gk["event_paths"]:
                with open(ep, encoding="utf-8") as efh:
                    loaded_events.append(json.load(efh))
            hotspots = country_finder.find_candidate_hotspots(adsb_info["tracks_path"], loaded_events, max_hotspots=3)
            if not hotspots:
                raise RuntimeError(
                    f"No matching 2-flyover ΔT intersections found across '{country}' in {start_iso}..{end_iso}."
                )
            search_bbox = hotspots[0]["bbox"]
            _append_log(
                job_id,
                f"Found {len(hotspots)} country-wide hotspot(s); top hotspot at "
                f"{hotspots[0]['center_lat']:.3f}, {hotspots[0]['center_lon']:.3f} (ΔT err {hotspots[0]['dt_err_s']:.1f}s).",
            )

        # Stage 4: DEM Prep
        _update_job(job_id, stage="dem_prep", progress_pct=70)
        dem_info = dem_cache.prepare_elevation(search_bbox, default_elev_m=ground_elev_m, allow_download=allow_dem_download)
        _update_job(job_id, dem=dem_info)
        _append_log(job_id, f"Elevation model: {dem_info['mode']} ({dem_info['note']})")

        # Stage 5: Search & Emission-Time Scoring
        _update_job(job_id, stage="geolocating", progress_pct=85)
        _append_log(job_id, "Running 200m search funnel and emission-time scoring...")
        event_paths = gk["event_paths"]
        cands_path = os.path.join(workdir, "cands.npy")
        result_path = os.path.join(workdir, "result.json")
        bbox_str = ",".join(f"{v:.6f}" for v in search_bbox)

        elev_args = (
            ["--dem", *dem_info["dem_paths"]]
            if dem_info["mode"] == "copernicus_30m"
            else ["--ground-elev", str(dem_info["ground_elev_m"])]
        )
        temp_args = ["--temp-c", str(temp_c)] if temp_c is not None else []
        clock_args = []
        if rec_start:
            clock_args.extend(["--rec-start", rec_start])
            if rec_start_tol is not None:
                clock_args.extend(["--rec-start-tol", str(rec_start_tol)])

        search_cmd = [
            sys.executable, config.AFG_CLI_PATH, "search",
            "--tracks", adsb_info["tracks_path"],
            "--events", *event_paths,
            "--bbox", bbox_str,
            "--rec-duration", str(meta.duration_s),
            *elev_args,
            *temp_args,
            *clock_args,
            "--out", cands_path,
        ]
        sres = subprocess.run(search_cmd, capture_output=True, text=True, check=False)
        if sres.returncode != 0 or not os.path.exists(cands_path):
            raise RuntimeError(f"search failed: {sres.stderr.strip() or sres.stdout.strip()}")

        score_cmd = [
            sys.executable, config.AFG_CLI_PATH, "score",
            "--tracks", adsb_info["tracks_path"],
            "--spec", gk["spec_path"],
            "--events", *event_paths,
            "--cands", cands_path,
            "--heat-radius", "800",
            "--heat-step", "40",
            *elev_args,
            *temp_args,
            *clock_args,
            "--out", result_path,
        ]
        scres = subprocess.run(score_cmd, capture_output=True, text=True, check=False)
        if scres.returncode != 0 or not os.path.exists(result_path):
            raise RuntimeError(f"score failed: {scres.stderr.strip() or scres.stdout.strip()}")

        with open(result_path, encoding="utf-8") as fh:
            result = json.load(fh)

        best = result["best"]
        matched_flights = [f for f in (best.get("flight1"), best.get("flight2")) if f]
        tracks_geojson = adsb_cache.extract_flight_tracks_geojson(adsb_info["tracks_path"], matched_flights)
        with open(os.path.join(workdir, "tracks.geojson"), "w", encoding="utf-8") as fh:
            json.dump(tracks_geojson, fh)

        result["tracks_geojson"] = tracks_geojson
        result["heatmap_points"] = _load_heatmap_points(os.path.join(workdir, "result.heatmap.csv"))
        result["plateau_points"] = _load_plateau_points(os.path.join(workdir, "result.plateau.csv"))
        result["heatmap_png"] = "result.heatmap.png" if os.path.exists(os.path.join(workdir, "result.heatmap.png")) else None

        if truth_observer:
            err_m = 6371000.0 * math.hypot(
                math.radians(best["lat"] - truth_observer["lat"]),
                math.radians(best["lon"] - truth_observer["lon"]) * math.cos(math.radians(truth_observer["lat"])),
            )
            result["truth_observer"] = truth_observer
            result["truth_error_m"] = round(err_m, 1)

        _append_log(
            job_id,
            f"Completed: {best['lat']:.5f}, {best['lon']:.5f} | verdict: {result.get('verdict')}",
        )
        _update_job(job_id, status="completed", stage="completed", progress_pct=100, result=result)

    except Exception as exc:
        _append_log(job_id, f"Error: {exc}")
        _update_job(job_id, status="failed", stage="error", progress_pct=100, error=str(exc))


def submit_demo_job(seed: int = 23) -> Dict[str, Any]:
    job = create_job_record("synthetic_demo", {"seed": seed})
    job_id = job["job_id"]
    workdir = job["workdir"]

    def _run():
        try:
            _update_job(job_id, status="running", stage="simulating", progress_pct=5)
            _append_log(job_id, f"Generating synthetic blind test (seed={seed})...")
            sim_dir = os.path.join(workdir, "sim")
            cmd = [sys.executable, config.AFG_CLI_PATH, "simulate", "--out", sim_dir, "--seed", str(seed)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"simulate failed: {res.stderr.strip()}")
            with open(os.path.join(sim_dir, "truth.json"), encoding="utf-8") as fh:
                truth = json.load(fh)

            _run_pipeline(
                job_id=job_id,
                media_path=os.path.join(sim_dir, "recording.wav"),
                adsb_src=os.path.join(sim_dir, "traces"),
                start_iso=truth["day_window"][0],
                end_iso=truth["day_window"][1],
                bbox=tuple(truth["bbox"]),
                ground_elev_m=250.0,
                truth_observer=truth.get("observer"),
            )
        except Exception as exc:
            _append_log(job_id, f"Simulation error: {exc}")
            _update_job(job_id, status="failed", stage="error", progress_pct=100, error=str(exc))

    _EXECUTOR.submit(_run)
    return job


def submit_upload_job(
    media_path: str,
    adsb_src: str,
    start_iso: str,
    end_iso: str,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    country: Optional[str] = None,
    rec_start: Optional[str] = None,
    rec_start_tol: Optional[float] = None,
    temp_c: Optional[float] = None,
    ground_elev_m: float = 250.0,
    allow_dem_download: bool = False,
) -> Dict[str, Any]:
    params = {
        "media_path": os.path.basename(media_path),
        "adsb_src": adsb_src,
        "start_iso": start_iso,
        "end_iso": end_iso,
        "bbox": list(bbox) if bbox else None,
        "country": country,
        "rec_start": rec_start,
        "rec_start_tol": rec_start_tol,
        "temp_c": temp_c,
        "ground_elev_m": ground_elev_m,
    }
    job = create_job_record("upload", params)
    _EXECUTOR.submit(
        _run_pipeline,
        job["job_id"],
        media_path,
        adsb_src,
        start_iso,
        end_iso,
        bbox,
        country,
        rec_start,
        rec_start_tol,
        temp_c,
        ground_elev_m,
        allow_dem_download,
    )
    return job

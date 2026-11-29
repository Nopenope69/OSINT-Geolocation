"""Step 4: Async background worker orchestrating the 5-stage Doppler geolocation pipeline."""
import csv
import datetime as dt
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

from . import (
    adsb_cache,
    adsb_fetch,
    adsb_providers,
    atmosphere,
    config,
    country_finder,
    coverage,
    dem_cache,
    ingest,
    timeutil,
)

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}

Bbox = Tuple[float, float, float, float]


class PipelineError(RuntimeError):
    """An expected failure with a message meant for the user."""


def _save_job(job: Dict[str, Any]) -> None:
    workdir = job["workdir"]
    os.makedirs(workdir, exist_ok=True)
    path = os.path.join(workdir, "job.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(job, fh, indent=2, default=str)
    os.replace(tmp, path)  # atomic: readers never see a half-written file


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


def _recover_jobs() -> None:
    """Reload past jobs after a restart; anything that was mid-run is marked failed instead of hanging."""
    if not os.path.isdir(config.JOBS_DIR):
        return
    for name in os.listdir(config.JOBS_DIR):
        path = os.path.join(config.JOBS_DIR, name, "job.json")
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                job = json.load(fh)
        except (OSError, ValueError):
            continue
        if job.get("status") in ("queued", "running"):
            job.update(status="failed", stage="interrupted", progress_pct=100,
                       error="Server restarted while this job was running; submit it again.")
            try:
                _save_job(job)
            except OSError:
                pass
        _JOBS[job["job_id"]] = job


_recover_jobs()


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        if job_id in _JOBS:
            return dict(_JOBS[job_id])
    return None


def list_jobs() -> List[Dict[str, Any]]:
    with _LOCK:
        jobs = sorted(_JOBS.values(), key=lambda x: -x["created_at"])
        # The list view does not need full results (heatmaps can be large)
        return [{k: v for k, v in j.items() if k not in ("result", "logs", "gatekeeper")} for j in jobs]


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
        "time_info": None,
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
    with open(csv_path, encoding="utf-8") as fh:
        return [{"lat": float(r["lat"]), "lon": float(r["lon"]), "score": float(r["score"])}
                for r in csv.DictReader(fh)]


def _load_plateau_points(csv_path: str) -> List[List[float]]:
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, encoding="utf-8") as fh:
        return [[float(r["lon"]), float(r["lat"])] for r in csv.DictReader(fh)]


def _run(cmd: List[str], what: str) -> None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=config.SUBPROCESS_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(f"{what} timed out after {config.SUBPROCESS_TIMEOUT_S} s") from exc
    if res.returncode != 0:
        raise PipelineError(f"{what} failed: {res.stderr.strip()[-2000:] or res.stdout.strip()[-2000:]}")


def _resolve_times(
    job_id: str,
    meta: ingest.MediaMetadata,
    start_iso: Optional[str],
    end_iso: Optional[str],
    rec_start: Optional[str],
    rec_start_tol: Optional[float],
    tz_name: str,
    use_metadata_time: bool,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Decide the ADS-B search window and recording clock from user input and file metadata."""
    inferred = timeutil.infer_recording_time(meta.raw_tags, meta.stream_tags, meta.duration_s, filename=filename)
    info: Dict[str, Any] = {"metadata": inferred, "timezone": tz_name}

    if inferred.get("found"):
        _append_log(job_id, f"File timestamp ({inferred['source']} = {inferred['raw_value']}) -> recording start "
                            f"~{inferred['rec_start_iso']} ±{inferred['rec_start_tol_s']:.0f} s")
    for w in inferred.get("warnings", []):
        _append_log(job_id, f"Metadata note: {w}")
    if inferred.get("location"):
        _append_log(job_id, f"File carries a GPS tag ({inferred['location']}); compare it with the result.")

    if start_iso and end_iso:
        t0 = timeutil.parse_user_time(start_iso, tz_name)
        t1 = timeutil.parse_user_time(end_iso, tz_name)
        info["window_source"] = "user"
    elif use_metadata_time and inferred.get("found"):
        t0 = timeutil.parse_user_time(inferred["window_start_iso"])
        t1 = timeutil.parse_user_time(inferred["window_end_iso"])
        info["window_source"] = "metadata"
    else:
        raise PipelineError("No recording time: the file has no usable timestamp, so enter a search window "
                            "(start and end) in your local time.")

    clock_start, clock_tol = None, None
    if rec_start:
        clock_start = timeutil.parse_user_time(rec_start, tz_name)
        clock_tol = rec_start_tol
        info["clock_source"] = "user"
    elif use_metadata_time and inferred.get("found"):
        cand = timeutil.parse_user_time(inferred["rec_start_iso"])
        if t0 <= cand <= t1:
            clock_start, clock_tol = cand, inferred["rec_start_tol_s"]
            info["clock_source"] = "metadata"
        else:
            _append_log(job_id, "File timestamp lies outside your search window; not using it as the clock.")

    info.update({
        "window_start_iso": timeutil.to_iso_z(t0),
        "window_end_iso": timeutil.to_iso_z(t1),
        "rec_start_iso": timeutil.to_iso_z(clock_start) if clock_start else None,
        "rec_start_tol_s": clock_tol,
    })
    return info


def _search_and_score(
    workdir: str,
    out_subdir: str,
    tracks_path: str,
    gk: Dict[str, Any],
    search_bbox: Bbox,
    duration_s: float,
    dem_info: Dict[str, Any],
    temp_c: Optional[float],
    rec_start: Optional[str],
    rec_start_tol: Optional[float],
    wind_speed_ms: Optional[float] = None,
    wind_dir_deg: Optional[float] = None,
) -> Dict[str, Any]:
    out_dir = os.path.join(workdir, out_subdir) if out_subdir else workdir
    os.makedirs(out_dir, exist_ok=True)
    cands_path = os.path.join(out_dir, "cands.npy")
    result_path = os.path.join(out_dir, "result.json")
    bbox_str = ",".join(f"{v:.6f}" for v in search_bbox)

    elev_args = (
        ["--dem", *dem_info["dem_paths"]]
        if dem_info["mode"] in ("copernicus_30m", "fabdem_30m")
        else ["--ground-elev", str(dem_info["ground_elev_m"])]
    )
    temp_args = ["--temp-c", str(temp_c)] if temp_c is not None else []
    wind_args = (
        ["--wind-speed", str(wind_speed_ms), "--wind-dir", str(wind_dir_deg)]
        if (wind_speed_ms is not None and wind_dir_deg is not None and wind_speed_ms > 0)
        else []
    )
    clock_args: List[str] = []
    if rec_start:
        clock_args.extend(["--rec-start", rec_start])
        if rec_start_tol is not None:
            clock_args.extend(["--rec-start-tol", str(rec_start_tol)])

    _run([
        sys.executable, config.AFG_CLI_PATH, "search",
        "--tracks", tracks_path,
        "--events", *gk["event_paths"],
        "--bbox", bbox_str,
        "--rec-duration", str(duration_s),
        *elev_args, *temp_args, *clock_args,
        "--out", cands_path,
    ], "search")
    _run([
        sys.executable, config.AFG_CLI_PATH, "score",
        "--tracks", tracks_path,
        "--spec", gk["spec_path"],
        "--events", *gk["event_paths"],
        "--cands", cands_path,
        "--heat-radius", "800",
        "--heat-step", "40",
        *elev_args, *temp_args, *wind_args, *clock_args,
        "--out", result_path,
    ], "score")

    with open(result_path, encoding="utf-8") as fh:
        result = json.load(fh)
    prefix = f"{out_subdir}/" if out_subdir else ""
    result["heatmap_points"] = _load_heatmap_points(os.path.join(out_dir, "result.heatmap.csv"))
    result["plateau_points"] = _load_plateau_points(os.path.join(out_dir, "result.plateau.csv"))
    result["heatmap_png"] = (prefix + "result.heatmap.png"
                             if os.path.exists(os.path.join(out_dir, "result.heatmap.png")) else None)
    result["search_bbox"] = list(search_bbox)
    return result


def _result_rank(result: Dict[str, Any]) -> Tuple[int, float]:
    best = result.get("best") or {}
    consistent = (best.get("trace_check") or {}).get("consistent") is not False
    return (1 if consistent else 0, float(best.get("total") or 0.0))


def _run_pipeline(
    job_id: str,
    media_path: str,
    adsb_provider: str = "local",
    adsb_src: Optional[str] = None,
    start_iso: Optional[str] = None,
    end_iso: Optional[str] = None,
    bbox: Optional[Bbox] = None,
    country: Optional[str] = None,
    rec_start: Optional[str] = None,
    rec_start_tol: Optional[float] = None,
    temp_c: Optional[float] = None,
    ground_elev_m: float = 250.0,
    allow_dem_download: bool = True,
    tz_name: str = "UTC",
    use_metadata_time: bool = True,
    auto_atmosphere: bool = True,
    qnh_hpa: Optional[float] = None,
    use_gps_prior: bool = False,
    win_s: float = 1.0,
    hop_s: float = 0.2,
    fmin: float = 40.0,
    fmax: float = 400.0,
    channel: str = "mix",
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    no_monotone: bool = False,
    truth_observer: Optional[Dict[str, Any]] = None,
) -> None:
    workdir = _JOBS[job_id]["workdir"]
    try:
        # Stage 1: Ingestion
        _update_job(job_id, status="running", stage="ingesting", progress_pct=8)
        _append_log(job_id, f"Probing media with ffprobe: {os.path.basename(media_path)}")
        meta = ingest.probe_media(media_path)
        if not meta.has_audio:
            raise PipelineError("Uploaded media has no audio stream.")
        wav_path = os.path.join(workdir, "normalized.wav")
        ingest.normalize_to_wav(media_path, wav_path, fs=8000)
        _update_job(job_id, metadata={
            "duration_s": meta.duration_s,
            "creation_time_utc": meta.creation_time_utc,
            "sample_rate": meta.sample_rate,
            "channels": meta.channels,
        })
        _append_log(job_id, f"Audio normalized ({meta.duration_s:.1f}s @ 8000 Hz mono).")

        # Stage 2: Metadata & Timestamp Analysis
        _update_job(job_id, stage="metadata_analysis", progress_pct=16)
        time_info = _resolve_times(job_id, meta, start_iso, end_iso, rec_start, rec_start_tol, tz_name,
                                   use_metadata_time, filename=os.path.basename(media_path))
        _update_job(job_id, time_info=time_info)
        win0, win1 = time_info["window_start_iso"], time_info["window_end_iso"]
        clock_iso, clock_tol = time_info["rec_start_iso"], time_info["rec_start_tol_s"]
        _append_log(job_id, f"ADS-B window {win0} .. {win1} ({time_info['window_source']})"
                            + (f"; recording clock {clock_iso} ±{clock_tol or 60:.0f} s" if clock_iso else ""))

        gps_prior = (time_info.get("metadata") or {}).get("gps_prior")
        if bbox is None and use_gps_prior and gps_prior:
            pad = 0.35
            bbox = (gps_prior["lat"] - pad, gps_prior["lat"] + pad, gps_prior["lon"] - pad, gps_prior["lon"] + pad)
            _append_log(job_id, f"Using unverified embedded GPS ({gps_prior['lat']:.4f}, {gps_prior['lon']:.4f}) as search-area prior.")

        # Stage 2: Gatekeeper
        _update_job(job_id, stage="gatekeeper", progress_pct=25)
        _append_log(job_id, "Running whitened spectrogram + Viterbi Doppler gatekeeper...")
        gk = ingest.run_gatekeeper(
            wav_path, os.path.join(workdir, "gk"), win_s=win_s, hop_s=hop_s,
            fmin=fmin, fmax=fmax, temp_c=temp_c, channel=channel,
            tmin=tmin, tmax=tmax, no_monotone=no_monotone,
        )
        gk_public = {
            "passed": gk["passed"],
            "reason": gk["reason"],
            "duration_s": gk["duration_s"],
            "spec_png": "gk/rec.png" if gk.get("spec_png") else None,
            "events": [
                {
                    **{k: v for k, v in ev.items() if k not in ("event_json", "trace_png", "fit_png")},
                    "trace_png": f"gk/{ev['name']}.png" if ev.get("trace_png") else None,
                    "fit_png": f"gk/{ev['name']}.fit.png" if ev.get("fit_png") else None,
                }
                for ev in gk.get("events", [])
            ],
        }
        gk_public["notes"] = gk.get("notes", [])
        _update_job(job_id, gatekeeper=gk_public)
        for note in gk.get("notes", []):
            _append_log(job_id, f"Detector: {note}")
        for ev in gk.get("events", []):
            for note in ev.get("notes") or []:
                _append_log(job_id, f"{ev['name']}: {note}")
        if not gk["passed"]:
            _append_log(job_id, f"Gatekeeper stopped job: {gk['reason']}")
            _update_job(job_id, status="failed", stage="gatekeeper_rejected", progress_pct=100, error=gk["reason"])
            return
        _append_log(job_id, gk["reason"])

        n_events = len(gk["event_paths"])
        single_event_mode = n_events < 2
        if single_event_mode and not clock_iso:
            raise PipelineError("Only one usable flyover was found. Single-flyover mode needs the recording "
                                "start time: enter it, or upload a file that still has its timestamp.")

        # Stage 4: ADS-B Retrieval
        _update_job(job_id, stage="adsb_fetch", progress_pct=38)
        ingest_bbox = bbox if bbox is not None else country_finder.get_country_bbox(country or "india")
        _append_log(job_id, f"Retrieving ADS-B traces via provider '{adsb_provider}'...")
        prov_info = adsb_providers.fetch_sources(
            adsb_provider,
            timeutil.parse_user_time(win0),
            timeutil.parse_user_time(win1),
            ingest_bbox,
            local_src=adsb_src,
            progress=lambda m: _append_log(job_id, m),
        )
        srcs = prov_info["sources"]
        for w in prov_info.get("warnings") or []:
            _append_log(job_id, f"ADS-B: {w}")

        # Stage 5: Multi-source Track Reconstruction
        if bbox is None:
            _update_job(job_id, stage="track_reconstruction", progress_pct=48)
            _append_log(job_id, "Reconstructing country-wide aircraft tracks...")
            adsb_info = adsb_cache.get_or_ingest_tracks(srcs, win0, win1, ingest_bbox)
            adsb_info["provider"] = adsb_provider
            adsb_info["provenance"] = prov_info.get("provenance")
            _update_job(job_id, adsb=adsb_info)
            _append_log(job_id, f"Tracks ready (cache_hit={adsb_info['cache_hit']}, format={adsb_info['format']}).")

        # Stage 6: Candidate Geographic Discovery
        _update_job(job_id, stage="hotspot_discovery", progress_pct=56)
        if bbox is not None:
            areas = [("", bbox, None)]
        else:
            loaded_events = []
            for ep in gk["event_paths"]:
                with open(ep, encoding="utf-8") as efh:
                    loaded_events.append(json.load(efh))
            if not single_event_mode:
                _append_log(job_id, f"Scanning '{country}' for multi-flyover ΔT intersections...")
                hotspots = country_finder.find_candidate_hotspots(adsb_info["tracks_path"], loaded_events, max_hotspots=5)
            else:
                _append_log(job_id, f"Scanning '{country}' for single-flyover corridors aligned with recording clock...")
                clock_unix = timeutil.parse_user_time(clock_iso).timestamp()
                hotspots = country_finder.find_single_event_hotspots(
                    adsb_info["tracks_path"], loaded_events[0], clock_unix, clock_tol or 60.0, max_hotspots=5
                )
            if not hotspots:
                raise PipelineError(
                    f"No matching flyover candidates found across '{country}' in {win0}..{win1}. "
                    "The aircraft may be missing from ADS-B coverage, or the time window is off."
                )
            _append_log(job_id, f"Found {len(hotspots)} candidate region(s): " + "; ".join(
                f"{h['center_lat']:.3f},{h['center_lon']:.3f} (err {h['dt_err_s']:.1f}s)" for h in hotspots))
            areas = [(f"hs{i + 1}", h["bbox"], h.get("t_unix")) for i, h in enumerate(hotspots)]

        # Stages 7-10 per candidate region: atmosphere, radiosonde, terrain, search & score
        results: List[Dict[str, Any]] = []
        failures: List[str] = []
        t0_unix = timeutil.parse_user_time(win0).timestamp()
        t1_unix = timeutil.parse_user_time(win1).timestamp()
        for i, (sub, area, area_t) in enumerate(areas):
            label = sub or "search area"
            base_pct = 60 + int(30 * i / len(areas))

            # Candidate-specific atmospheric & radiosonde retrieval
            _update_job(job_id, stage="atmospheric_retrieval", progress_pct=base_pct)
            lat_c, lon_c = 0.5 * (area[0] + area[1]), 0.5 * (area[2] + area[3])
            if clock_iso:
                t_ref = timeutil.parse_user_time(clock_iso) + dt.timedelta(seconds=meta.duration_s / 2)
            elif area_t is not None:
                t_ref = dt.datetime.fromtimestamp(area_t, dt.timezone.utc)
            else:
                t_ref = timeutil.parse_user_time(win0) + (timeutil.parse_user_time(win1)
                                                          - timeutil.parse_user_time(win0)) / 2
            _update_job(job_id, stage="radiosonde_selection", progress_pct=min(88, base_pct + 4))
            if auto_atmosphere:
                cond = atmosphere.local_conditions(lat_c, lon_c, t_ref, include_upper_air=True)
            else:
                cond = {"geoid_n_m": 0.0, "qnh_hpa": None, "temp_c": None, "metar": None, "upper_air": None,
                        "notes": ["altitude corrections off (geoid N = 0, QNH 1013.25 hPa)"]}
            ua = cond.get("upper_air") or {}
            area_qnh = qnh_hpa if qnh_hpa is not None else cond["qnh_hpa"]
            area_temp = temp_c if temp_c is not None else (ua.get("effective_temp_c") if ua else cond["temp_c"])
            m = cond.get("metar") or {}
            st = ua.get("selected_station") or {}
            _append_log(job_id, f"[{label}] datum: geoid N {cond['geoid_n_m']:+.1f} m, QNH "
                                + (f"{area_qnh:.1f} hPa" if area_qnh else "1013.25 hPa (standard)")
                                + (" (manual)" if qnh_hpa is not None else
                                   f" from {m['icao']} ({m['dist_km']:.0f} km)" if m else "")
                                + (f", radiosonde {st['id']} ({st['dist_km']:.0f} km)" if st else "")
                                + (f", c_eff={ua['c_eff_ms']:.1f} m/s ({ua.get('profile_quality')})" if ua else ""))
            for note in cond.get("notes", []):
                _append_log(job_id, f"[{label}] {note}")

            area_tracks = adsb_cache.get_or_ingest_tracks(srcs, win0, win1, area, qnh_hpa=area_qnh,
                                                          geoid_n=cond["geoid_n_m"])
            if bbox is not None:
                adsb_info = {**area_tracks, "provider": adsb_provider, "provenance": prov_info.get("provenance")}
                _update_job(job_id, adsb=adsb_info)
                _append_log(job_id, f"Tracks ready (cache_hit={area_tracks['cache_hit']}, "
                                    f"format={area_tracks['format']}).")

            area_cov = coverage.assess_region_coverage(area_tracks["tracks_path"], area, t0_unix, t1_unix)

            _update_job(job_id, stage="terrain_analysis", progress_pct=min(90, base_pct + 8))
            dem_info = dem_cache.prepare_elevation(area, default_elev_m=ground_elev_m,
                                                   allow_download=allow_dem_download)
            _append_log(job_id, f"[{label}] elevation: {dem_info['mode']} ({dem_info['note']})")

            _update_job(job_id, stage="geolocating", progress_pct=min(93, base_pct + 12))
            _append_log(job_id, f"[{label}] running 200 m search funnel and emission-time scoring...")
            try:
                res = _search_and_score(
                    workdir, sub, area_tracks["tracks_path"], gk, area, meta.duration_s,
                    dem_info, area_temp, clock_iso, clock_tol,
                    wind_speed_ms=ua.get("wind_speed_ms"), wind_dir_deg=ua.get("wind_dir_deg"),
                )
            except PipelineError as exc:
                failures.append(f"{label}: {exc}")
                _append_log(job_id, f"[{label}] no result: {exc}")
                continue
            b = res["best"]
            matched = [f for f in (b.get("flight1"), b.get("flight2")) if f]
            terrain_screen = dem_cache.analyze_terrain(dem_info, b["lat"], b["lon"], area_tracks["tracks_path"], matched)
            res["dem"] = dem_info
            res["terrain_analysis"] = terrain_screen
            res["coverage"] = area_cov
            res["area_label"] = label
            res["atmosphere"] = {**cond, "qnh_used_hpa": area_qnh or 1013.25, "temp_used_c": area_temp}
            res["tracks_path"] = area_tracks["tracks_path"]
            _append_log(job_id, f"[{label}] best {b['lat']:.5f},{b['lon']:.5f} score {b.get('total', 0):.3f} "
                                f"| coverage={area_cov['coverage_tier']} ({area_cov['usable_tracks']} tracks) | {res.get('verdict')}")
            results.append(res)

        if not results:
            raise PipelineError("Search found no consistent location. " + " | ".join(failures))

        # Stage 11: Final Verification & Confidence Assessment
        _update_job(job_id, stage="verifying", progress_pct=96)
        results.sort(key=_result_rank, reverse=True)
        result = results[0]
        result["alternatives"] = [
            {"area": r["area_label"], "lat": r["best"]["lat"], "lon": r["best"]["lon"],
             "score": r["best"].get("total"), "verdict": r.get("verdict"),
             "coverage_tier": (r.get("coverage") or {}).get("coverage_tier")}
            for r in results[1:]
        ]
        result["confidence"] = coverage.assess_confidence(
            result,
            result.get("coverage") or {},
            (result.get("atmosphere") or {}).get("upper_air"),
            result.get("terrain_analysis"),
            n_events,
            single_event_mode=single_event_mode,
        )
        _update_job(job_id, dem=result["dem"])

        best = result["best"]
        matched_flights = [f for f in (best.get("flight1"), best.get("flight2")) if f]
        tracks_geojson = adsb_cache.extract_flight_tracks_geojson(result["tracks_path"], matched_flights)
        result.pop("tracks_path", None)
        with open(os.path.join(workdir, "tracks.geojson"), "w", encoding="utf-8") as fh:
            json.dump(tracks_geojson, fh)
        result["tracks_geojson"] = tracks_geojson

        if truth_observer:
            err_m = 6371000.0 * math.hypot(
                math.radians(best["lat"] - truth_observer["lat"]),
                math.radians(best["lon"] - truth_observer["lon"]) * math.cos(math.radians(truth_observer["lat"])),
            )
            result["truth_observer"] = truth_observer
            result["truth_error_m"] = round(err_m, 1)

        _append_log(job_id, f"Completed: {best['lat']:.5f}, {best['lon']:.5f} | verdict: {result.get('verdict')}")
        _update_job(job_id, status="completed", stage="completed", progress_pct=100, result=result)

    except Exception as exc:  # noqa: BLE001 - every failure must end the job visibly
        known = (PipelineError, ValueError, adsb_fetch.FetchError)
        msg = str(exc) if isinstance(exc, known) else f"{type(exc).__name__}: {exc}"
        _append_log(job_id, f"Error: {msg}")
        _update_job(job_id, status="failed", stage="error", progress_pct=100, error=msg)


def submit_demo_job(seed: int = 23) -> Dict[str, Any]:
    job = create_job_record("synthetic_demo", {"seed": seed})
    job_id = job["job_id"]
    workdir = job["workdir"]

    def _run_demo():
        try:
            _update_job(job_id, status="running", stage="simulating", progress_pct=5)
            _append_log(job_id, f"Generating synthetic blind test (seed={seed})...")
            sim_dir = os.path.join(workdir, "sim")
            _run([sys.executable, config.AFG_CLI_PATH, "simulate", "--out", sim_dir, "--seed", str(seed)], "simulate")
            with open(os.path.join(sim_dir, "truth.json"), encoding="utf-8") as fh:
                truth = json.load(fh)

            _run_pipeline(
                job_id=job_id,
                media_path=os.path.join(sim_dir, "recording.wav"),
                adsb_provider="local",
                adsb_src=os.path.join(sim_dir, "traces"),
                start_iso=truth["day_window"][0],
                end_iso=truth["day_window"][1],
                bbox=tuple(truth["bbox"]),
                ground_elev_m=250.0,
                allow_dem_download=False,
                use_metadata_time=False,
                auto_atmosphere=False,  # the simulator writes standard-QNH, N = 0 altitudes
                truth_observer=truth.get("observer"),
            )
        except Exception as exc:  # noqa: BLE001
            _append_log(job_id, f"Simulation error: {exc}")
            _update_job(job_id, status="failed", stage="error", progress_pct=100, error=str(exc))

    _EXECUTOR.submit(_run_demo)
    return job


def submit_upload_job(
    media_path: str,
    adsb_provider: str = "local",
    adsb_src: Optional[str] = None,
    start_iso: Optional[str] = None,
    end_iso: Optional[str] = None,
    bbox: Optional[Bbox] = None,
    country: Optional[str] = None,
    rec_start: Optional[str] = None,
    rec_start_tol: Optional[float] = None,
    temp_c: Optional[float] = None,
    ground_elev_m: float = 250.0,
    allow_dem_download: bool = True,
    tz_name: str = "UTC",
    use_metadata_time: bool = True,
    auto_atmosphere: bool = True,
    qnh_hpa: Optional[float] = None,
    use_gps_prior: bool = False,
    win_s: float = 1.0,
    hop_s: float = 0.2,
    fmin: float = 40.0,
    fmax: float = 400.0,
    channel: str = "mix",
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    no_monotone: bool = False,
) -> Dict[str, Any]:
    params = {
        "use_gps_prior": use_gps_prior,
        "win_s": win_s,
        "hop_s": hop_s,
        "fmin": fmin,
        "fmax": fmax,
        "channel": channel,
        "tmin": tmin,
        "tmax": tmax,
        "no_monotone": no_monotone,
        "auto_atmosphere": auto_atmosphere,
        "qnh_hpa": qnh_hpa,
        "media_path": os.path.basename(media_path),
        "adsb_provider": adsb_provider,
        "adsb_src": adsb_src,
        "start_iso": start_iso,
        "end_iso": end_iso,
        "timezone": tz_name,
        "bbox": list(bbox) if bbox else None,
        "country": country,
        "rec_start": rec_start,
        "rec_start_tol": rec_start_tol,
        "use_metadata_time": use_metadata_time,
        "temp_c": temp_c,
        "ground_elev_m": ground_elev_m,
        "allow_dem_download": allow_dem_download,
    }
    job = create_job_record("upload", params)
    _EXECUTOR.submit(
        _run_pipeline,
        job_id=job["job_id"],
        media_path=media_path,
        adsb_provider=adsb_provider,
        adsb_src=adsb_src,
        start_iso=start_iso,
        end_iso=end_iso,
        bbox=bbox,
        country=country,
        rec_start=rec_start,
        rec_start_tol=rec_start_tol,
        temp_c=temp_c,
        ground_elev_m=ground_elev_m,
        allow_dem_download=allow_dem_download,
        tz_name=tz_name,
        use_metadata_time=use_metadata_time,
        auto_atmosphere=auto_atmosphere,
        qnh_hpa=qnh_hpa,
        use_gps_prior=use_gps_prior,
        win_s=win_s,
        hop_s=hop_s,
        fmin=fmin,
        fmax=fmax,
        channel=channel,
        tmin=tmin,
        tmax=tmax,
        no_monotone=no_monotone,
    )
    return job


def submit_thunder_job(
    media_path: str,
    strikes_path: str,
    bbox: Bbox,
    start_iso: str,
    end_iso: str,
    tz_name: str = "UTC",
    grid_m: float = 2000.0,
    temp_c: Optional[float] = None,
    ground_elev_m: float = 250.0,
    allow_dem_download: bool = True,
) -> Dict[str, Any]:
    """Run thunder-envelope geolocation against a lightning strike CSV (time,lat,lon)."""
    params = {
        "media_path": os.path.basename(media_path),
        "strikes_path": os.path.basename(strikes_path),
        "bbox": list(bbox),
        "start_iso": start_iso,
        "end_iso": end_iso,
        "timezone": tz_name,
        "grid_m": grid_m,
        "temp_c": temp_c,
        "ground_elev_m": ground_elev_m,
        "allow_dem_download": allow_dem_download,
    }
    job = create_job_record("thunder", params)
    job_id = job["job_id"]
    workdir = job["workdir"]

    def _run_thunder():
        try:
            _update_job(job_id, status="running", stage="ingesting", progress_pct=15)
            _append_log(job_id, f"Probing media: {os.path.basename(media_path)}")
            meta = ingest.probe_media(media_path)
            if not meta.has_audio:
                raise PipelineError("Uploaded media has no audio stream.")
            wav_path = os.path.join(workdir, "normalized.wav")
            ingest.normalize_to_wav(media_path, wav_path, fs=8000)

            t0 = timeutil.to_iso_z(timeutil.parse_user_time(start_iso, tz_name))
            t1 = timeutil.to_iso_z(timeutil.parse_user_time(end_iso, tz_name))

            _update_job(job_id, stage="dem_prep", progress_pct=45)
            dem_info = dem_cache.prepare_elevation(bbox, default_elev_m=ground_elev_m,
                                                   allow_download=allow_dem_download)
            _update_job(job_id, dem=dem_info)
            _append_log(job_id, f"Elevation: {dem_info['mode']} ({dem_info['note']})")

            _update_job(job_id, stage="geolocating", progress_pct=70)
            _append_log(job_id, f"Running thunder envelope correlation (grid={grid_m:.0f} m)...")
            out_json = os.path.join(workdir, "thunder.json")
            elev_args = (
                ["--dem", *dem_info["dem_paths"]]
                if dem_info["mode"] == "copernicus_30m"
                else ["--ground-elev", str(dem_info["ground_elev_m"])]
            )
            temp_args = ["--temp-c", str(temp_c)] if temp_c is not None else []
            _run([
                sys.executable, config.AFG_CLI_PATH, "thunder",
                "--audio", wav_path,
                "--strikes", strikes_path,
                "--bbox", ",".join(f"{v:.6f}" for v in bbox),
                "--grid", str(grid_m),
                "--start", t0,
                "--end", t1,
                *elev_args, *temp_args,
                "--out", out_json,
            ], "thunder")

            with open(out_json, encoding="utf-8") as fh:
                tdata = json.load(fh)
            top = tdata.get("top") or []
            if not top:
                raise PipelineError("Thunder mode produced no candidate locations.")

            best = top[0]
            heat_pts: List[Dict[str, float]] = []
            grid_csv = os.path.join(workdir, "thunder.grid.csv")
            if os.path.exists(grid_csv):
                with open(grid_csv, encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        heat_pts.append({
                            "lat": float(row["lat"]),
                            "lon": float(row["lon"]),
                            "score": float(row["cosine"]),
                        })

            result = {
                "verdict": f"THUNDER CORRELATION ({tdata.get('n_strikes', 0)} strikes, cosine {best['cosine']:.3f})",
                "best": {
                    "lat": best["lat"],
                    "lon": best["lon"],
                    "total": best["cosine"],
                    "rec_start_iso": best.get("rec_start_iso"),
                },
                "top": top,
                "n_nodes": tdata.get("n_nodes"),
                "n_strikes": tdata.get("n_strikes"),
                "dem": dem_info,
                "heatmap_points": heat_pts,
                "tracks_geojson": {"type": "FeatureCollection", "features": []},
            }
            _append_log(job_id, f"Completed thunder: {best['lat']:.5f}, {best['lon']:.5f} (cosine {best['cosine']:.3f})")
            _update_job(job_id, status="completed", stage="completed", progress_pct=100, result=result)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc) if isinstance(exc, (PipelineError, ValueError)) else f"{type(exc).__name__}: {exc}"
            _append_log(job_id, f"Error: {msg}")
            _update_job(job_id, status="failed", stage="error", progress_pct=100, error=msg)

    _EXECUTOR.submit(_run_thunder)
    return job

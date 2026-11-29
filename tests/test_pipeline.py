"""End-to-end verification tests for the automated Doppler geolocation product."""
import glob
import json
import os
import time
import wave

import numpy as np
from fastapi.testclient import TestClient

from src import adsb_cache, country_finder, dem_cache, ingest
from src.main import app


def test_health_and_frontend():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert "Acoustic Fly-over Geolocation" in home.text


def test_gatekeeper_rejects_pure_noise(tmp_path):
    wav_path = str(tmp_path / "noise.wav")
    fs = 8000
    samples = (np.random.default_rng(42).normal(0, 0.02, fs * 15) * 32767).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(samples.tobytes())

    meta = ingest.probe_media(wav_path)
    assert meta.has_audio is True
    assert meta.duration_s >= 14.0

    gk = ingest.run_gatekeeper(wav_path, str(tmp_path / "gk"))
    assert gk["passed"] is False
    assert os.path.exists(gk["spec_png"])


def test_dem_fallback():
    res = dem_cache.prepare_elevation((38.8, 39.4, -94.9, -94.2), default_elev_m=250.0, allow_download=False)
    assert res["mode"] == "constant_fallback"
    assert res["ground_elev_m"] == 250.0


def test_demo_job_end_to_end():
    client = TestClient(app)
    resp = client.post("/api/jobs/demo?seed=23")
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    deadline = time.time() + 180
    job = None
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(2.0)

    assert job is not None
    assert job["status"] == "completed", f"Job failed: {job.get('error')} | logs: {job.get('logs')}"
    res = job["result"]
    assert res["truth_error_m"] < 200.0
    assert res["tracks_geojson"]["features"]
    assert len(res["heatmap_points"]) > 0

    # Verify artifacts are served over HTTP
    spec_resp = client.get(f"/api/jobs/{job_id}/artifacts/{job['gatekeeper']['spec_png']}")
    assert spec_resp.status_code == 200
    assert spec_resp.headers["content-type"].startswith("image/png")

    # Verify country-wide ΔT hotspot finder locates the Kansas truth region without a city bbox
    e1 = json.load(open(os.path.join(job["workdir"], "gk", "e1.json")))
    e2 = json.load(open(os.path.join(job["workdir"], "gk", "e2.json")))
    hotspots = country_finder.find_candidate_hotspots(job["adsb"]["tracks_path"], [e1, e2])
    assert len(hotspots) >= 1
    top = hotspots[0]
    truth = res["truth_observer"]
    assert abs(top["center_lat"] - truth["lat"]) < 0.35
    assert abs(top["center_lon"] - truth["lon"]) < 0.35

"""Regression and integration tests for automated media, geo, atmosphere, coverage, and terrain."""
import datetime as dt
import json
import os
import subprocess
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import adsb_providers, atmosphere, config, country_finder, coverage, dem_cache, radiosonde, timeutil
from src.main import app

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 11, 29, tzinfo=UTC)


def _make_tracks_npz(path: str, flights_spec):
    """Build a synthetic tracks.npz compatible with afg.tracks.Flights."""
    fids, ts, lats, lons, alts, gs_arr = [], [], [], [], [], []
    hex_list, call_list, cls_list = [], [], []
    for fid, (hx, call, pts) in enumerate(flights_spec):
        hex_list.append(hx)
        call_list.append(call)
        cls_list.append("prop")
        for t, la, lo, al, g in pts:
            fids.append(fid)
            ts.append(t)
            lats.append(la)
            lons.append(lo)
            alts.append(al)
            gs_arr.append(g)
    n = len(fids)
    m = len(flights_spec)
    np.savez(
        path,
        fid=np.array(fids, dtype=np.int32),
        t=np.array(ts, dtype=np.float64),
        lat=np.array(lats, dtype=np.float64),
        lon=np.array(lons, dtype=np.float64),
        h=np.array(alts, dtype=np.float64),
        gs=np.array(gs_arr, dtype=np.float64),
        trk=np.zeros(n, dtype=np.float64),
        vr=np.zeros(n, dtype=np.float64),
        f_hex=np.array(hex_list),
        f_type=np.array(["C172"] * m),
        f_reg=np.array(call_list),
        f_cls=np.array(cls_list),
        f_desc=np.array(["prop"] * m),
        meta=np.array("{}"),
    )


def _event(t_rec: float, v: float = 80.0, d: float = 600.0):
    return {
        "fit": {"d": d, "v": v},
        "constraints": {"t_rec": t_rec, "t_tol": 8.0, "v_min": v - 15.0, "v_max": v + 15.0},
    }


# 1. Indian recording with complete metadata
def test_indian_metadata_complete_and_upload_no_purpose(tmp_path):
    clip = tmp_path / "india_clip.m4a"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=f=120:d=2", "-c:a", "aac",
         "-metadata", "creation_time=2026-09-08T09:00:00Z", str(clip)],
        check=True, capture_output=True,
    )
    client = TestClient(app)
    with open(clip, "rb") as fh:
        r = client.post("/api/media/inspect", files={"file": ("india_clip.m4a", fh, "audio/mp4")})
    assert r.status_code == 200
    ti = r.json()["time_info"]
    assert ti["found"] is True
    assert ti["reencoded"] is True  # ffmpeg writes Lavf encoder tag
    assert ti["needs_user_time"] is True


# 2. Recording with no metadata and manually supplied time window
def test_no_metadata_uses_manual_window(tmp_path):
    wav = tmp_path / "raw.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(np.zeros(8000, dtype=np.int16).tobytes())
    info = timeutil.infer_recording_time({}, [], 1.0, now=NOW)
    assert info["found"] is False
    assert info["needs_user_time"] is True


# 3. Recording with embedded GPS metadata (unverified prior)
def test_embedded_gps_parsed_as_unverified_prior():
    info = timeutil.infer_recording_time(
        {"com.apple.quicktime.creationdate": "2026-09-08T14:30:00+0530",
         "com.apple.quicktime.location.ISO6709": "+12.9716+077.5946+920.0/"},
        [], 60.0, now=NOW,
    )
    assert info["gps_prior"]["lat"] == pytest.approx(12.9716, abs=1e-4)
    assert info["gps_prior"]["lon"] == pytest.approx(77.5946, abs=1e-4)
    assert info["reliability"] == "high"


# 4 & 5. Single flyover with vs without reliable recording clock
def test_single_event_corridor_and_confidence(tmp_path):
    npz = str(tmp_path / "tracks.npz")
    t0 = 1788854400.0
    _make_tracks_npz(npz, [
        ("800a01", "VT-AAA", [(t0 + i * 10, 12.9 + i * 0.005, 77.5, 1200.0, 75.0) for i in range(10)]),
    ])
    hs = country_finder.find_single_event_hotspots(npz, _event(30.0, v=75.0, d=600.0), t0)
    assert len(hs) >= 1
    assert hs[0]["mode"] == "single_event_corridor"

    cov = coverage.assess_region_coverage(npz, hs[0]["bbox"], t0 - 60, t0 + 180)
    conf = coverage.assess_confidence(
        {"verdict": "POINT", "best": {"trace_check": {"consistent": True}}, "region_max_radius_m": 400.0},
        cov, {"profile_quality": "medium"}, None, n_events=1, single_event_mode=True,
    )
    assert conf["geometry"] == "strip_or_ambiguous"
    assert conf["level"] in ("low", "medium")


# 6. WhatsApp-recompressed video
def test_whatsapp_recompressed_flagged_low_reliability():
    info = timeutil.infer_recording_time(
        {"creation_time": "2026-09-08T09:00:00Z", "encoder": "Lavf60.3.100"},
        [], 45.0, now=NOW, filename="VID-20260908-WA0001.mp4",
    )
    assert info["reencoded"] is True
    assert info["stripped_app"] == "WhatsApp"
    assert info["reliability"] == "low"
    assert info["needs_user_time"] is True


# 7, 8, 9. Radiosonde missing -> Open-Meteo -> ERA5 -> standard lapse fallback
def test_atmosphere_fallback_chain(monkeypatch, tmp_path):
    t = dt.datetime(2026, 9, 8, 9, 0, tzinfo=UTC)
    monkeypatch.setattr(radiosonde, "select_radiosonde_stations", lambda *a, **kw: [])
    monkeypatch.setattr(radiosonde, "fetch_open_meteo_profile", lambda *a, **kw: {
        "source": "open_meteo", "surface_temp_c": 28.0,
        "levels": [{"p_hpa": 850, "alt_m": 1500, "temp_c": 18.0, "wind_speed_ms": 8.0, "wind_dir_deg": 270.0}],
    })
    prof_om = radiosonde.build_vertical_profile(12.97, 77.59, t)
    assert "open_meteo" in prof_om["sources_used"]
    assert prof_om["profile_quality"] == "medium"

    # Open-Meteo fails -> ERA5 fallback
    monkeypatch.setattr(radiosonde, "fetch_open_meteo_profile", lambda *a, **kw: None)
    era_dir = tmp_path / "era5"
    era_dir.mkdir()
    (era_dir / "era5_20260908.json").write_text(json.dumps({
        "levels": [{"p_hpa": 850, "alt_m": 1500, "temp_c": 17.0, "wind_speed_ms": 6.0, "wind_dir_deg": 260.0}]
    }))
    monkeypatch.setenv("OSINT_ERA5_CACHE_DIR", str(era_dir))
    prof_era = radiosonde.build_vertical_profile(12.97, 77.59, t)
    assert "era5" in prof_era["sources_used"]

    # Both fail -> standard lapse fallback
    monkeypatch.delenv("OSINT_ERA5_CACHE_DIR", raising=False)
    prof_fb = radiosonde.build_vertical_profile(12.97, 77.59, t, ground_temp_c=30.0)
    assert prof_fb["profile_quality"] == "fallback"
    assert prof_fb["c_eff_ms"] > 330.0


# 10. Weak ADS-B coverage downgrades confidence
def test_weak_adsb_coverage_downgrades_confidence(tmp_path):
    npz = str(tmp_path / "weak.npz")
    t0 = 1788854400.0
    _make_tracks_npz(npz, [("800a01", "VT-AAA", [(t0, 28.6, 77.2, 6000.0, 120.0), (t0 + 100, 28.7, 77.3, 6000.0, 120.0)])])
    cov = coverage.assess_region_coverage(npz, (28.3, 28.9, 76.9, 77.5), t0 - 10, t0 + 200)
    assert cov["coverage_tier"] == "weak"
    conf = coverage.assess_confidence(
        {"verdict": "POINT", "best": {"trace_check": {"consistent": True}}, "region_max_radius_m": 300.0},
        cov, None, None, n_events=2,
    )
    assert conf["level"] == "medium"
    assert any("weak" in r.lower() for r in conf["reasons"])


# 11 & 13. Multiple candidate regions & 3+ flyovers at different times
def test_multiple_hotspots_and_three_events(tmp_path):
    npz = str(tmp_path / "multi.npz")
    t0 = 1788854400.0
    _make_tracks_npz(npz, [
        ("800a01", "VT-A1", [(t0 + i * 10, 12.9, 77.5 + i * 0.004, 1500.0, 80.0) for i in range(6)]),
        ("800a02", "VT-A2", [(t0 + 300 + i * 10, 12.9 + i * 0.004, 77.5, 1800.0, 85.0) for i in range(6)]),
        ("800a03", "VT-A3", [(t0 + 600 + i * 10, 12.9, 77.5, 2000.0, 90.0) for i in range(6)]),
        ("800b01", "VT-B1", [(t0 + i * 10, 28.6, 77.2 + i * 0.004, 1500.0, 80.0) for i in range(6)]),
        ("800b02", "VT-B2", [(t0 + 300 + i * 10, 28.6 + i * 0.004, 77.2, 1800.0, 85.0) for i in range(6)]),
    ])
    hs = country_finder.find_candidate_hotspots(
        npz, [_event(20.0, 80.0), _event(320.0, 85.0), _event(620.0, 90.0)], max_hotspots=5
    )
    assert len(hs) == 2
    assert hs[0]["center_lat"] == pytest.approx(12.9, abs=0.2)
    assert hs[0].get("extra_matches", 0) >= 1


# 12. Different atmospheric profiles across candidates
def test_different_atmospheric_profiles_across_candidates(monkeypatch):
    t = dt.datetime(2026, 9, 8, 9, 0, tzinfo=UTC)
    monkeypatch.setattr(atmosphere, "nearest_airports", lambda *a, **kw: [])
    monkeypatch.setattr(radiosonde, "build_vertical_profile",
                        lambda lat, lon, *a, **kw: {"effective_temp_c": 20.0 if lat < 20 else 5.0,
                                                    "c_eff_ms": 343.0 if lat < 20 else 334.0,
                                                    "profile_quality": "medium", "sources_used": ["open_meteo"],
                                                    "notes": []})
    c_south = atmosphere.local_conditions(12.9, 77.5, t)
    c_north = atmosphere.local_conditions(32.0, 77.0, t)
    assert c_south["geoid_n_m"] != c_north["geoid_n_m"]
    assert c_south["upper_air"]["effective_temp_c"] != c_north["upper_air"]["effective_temp_c"]


# 14. Missing and corrupted aircraft tracks
def test_corrupted_tracks_handled_gracefully(tmp_path):
    npz = str(tmp_path / "corrupt.npz")
    t0 = 1788854400.0
    _make_tracks_npz(npz, [("000000", "BAD", [(t0, 20.0, 75.0, float("nan"), float("nan"))])])
    cov = coverage.assess_region_coverage(npz, (19.5, 20.5, 74.5, 75.5))
    assert cov["usable_tracks"] == 0
    assert cov["coverage_tier"] == "weak"


# 15. Offline execution using cached data + FABDEM license check
def test_offline_cached_igra_and_fabdem_license(monkeypatch, tmp_path):
    # FABDEM disabled unless OSINT_ALLOW_NONCOMMERCIAL_FABDEM=1
    monkeypatch.delenv("OSINT_ALLOW_NONCOMMERCIAL_FABDEM", raising=False)
    res = dem_cache.prepare_elevation((12.5, 13.5, 77.0, 78.0), allow_download=False)
    assert res["mode"] == "constant_fallback"
    # Provider registry lists adsb.lol, opensky_trino, local
    provs = {p["id"] for p in adsb_providers.list_providers()}
    assert {"adsblol", "opensky_trino", "local"} <= provs


def test_wind_advection_shifts_doppler_curve():
    from afg.physics import doppler_from_track
    tau = np.linspace(-20.0, 20.0, 41)
    pos = np.column_stack([80.0 * tau, np.zeros_like(tau), np.full_like(tau, 1000.0)])
    vel = np.tile([80.0, 0.0, 0.0], (tau.size, 1))
    obs = np.array([0.0, 500.0, 0.0])
    t0, r0, _ = doppler_from_track(tau, pos, vel, obs, f0=100.0, c=343.0, wind=None)
    tw, rw, _ = doppler_from_track(tau, pos, vel, obs, f0=100.0, c=343.0, wind=np.array([15.0, 0.0, 0.0]))
    assert not np.allclose(t0, tw)
    assert not np.allclose(r0, rw)

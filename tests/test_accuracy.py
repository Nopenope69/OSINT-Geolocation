"""Tests for altitude-datum corrections and the stricter gatekeeper."""
import datetime as dt
import json
import os
import wave

import numpy as np
import pytest

from src import adsb_cache, atmosphere, ingest

UTC = dt.timezone.utc


# --- Geoid ------------------------------------------------------------------------

def test_geoid_reference_points():
    # GeographicLib GeoidEval documentation example (egm96-5): 28.7068 m
    assert atmosphere.geoid_undulation(16.7758, -3.0094) == pytest.approx(28.71, abs=0.3)
    # Indian Ocean geoid low, the deepest on Earth (about -107 m)
    assert atmosphere.geoid_undulation(4.58, 78.83) < -100
    assert atmosphere.geoid_undulation(12.97, 77.59) == pytest.approx(-86.3, abs=1.0)  # Bangalore
    assert atmosphere.geoid_undulation(28.61, 77.21) == pytest.approx(-52.8, abs=1.0)  # Delhi


def test_geoid_wraps_longitude():
    assert atmosphere.geoid_undulation(10.0, 181.0) == pytest.approx(atmosphere.geoid_undulation(10.0, -179.0))


# --- METAR ------------------------------------------------------------------------

IEM_SAMPLE = """station,valid,tmpf,dwpf,relh,drct,sknt,p01i,alti,mslp,vsby
VOBL,2026-11-27 06:00,80.60,60.80,50.0,90,8,0.00,30.15,M,6.00
VOBL,2026-11-27 07:00,82.40,60.80,47.0,90,8,0.00,30.12,M,6.00
VOMM,2026-11-27 06:30,86.00,73.40,66.0,90,8,0.00,M,1013.0,6.00
MCI,2026-11-27 06:53,40.00,30.00,60.0,90,8,0.00,29.92,1013.2,10.00
"""


def test_parse_iem_csv_units():
    rows = atmosphere.parse_iem_csv(IEM_SAMPLE)
    vobl = rows[0]
    assert vobl["qnh_hpa"] == pytest.approx(30.15 * 33.8639, abs=0.01)  # 1021.0 hPa
    assert vobl["temp_c"] == pytest.approx(27.0, abs=0.01)
    assert rows[2]["qnh_hpa"] == pytest.approx(1013.0)  # falls back to mslp when alti is missing
    assert rows[0]["valid"] == dt.datetime(2026, 11, 27, 6, 0, tzinfo=UTC)


def test_pick_observation_prefers_nearest_station_then_time():
    rows = atmosphere.parse_iem_csv(IEM_SAMPLE)
    airports = [{"icao": "VOBL", "name": "Bengaluru", "dist_km": 30.0},
                {"icao": "VOMM", "name": "Chennai", "dist_km": 290.0}]
    obs = atmosphere.pick_observation(rows, airports, dt.datetime(2026, 11, 27, 6, 40, tzinfo=UTC))
    assert obs["icao"] == "VOBL" and obs["valid"].hour == 7
    # Outside the time limit nothing is picked
    assert atmosphere.pick_observation(rows, airports, dt.datetime(2026, 11, 27, 12, 0, tzinfo=UTC)) is None


def test_us_station_id_mapping():
    rows = atmosphere.parse_iem_csv(IEM_SAMPLE)
    obs = atmosphere.pick_observation(rows, [{"icao": "KMCI", "name": "Kansas City", "dist_km": 20.0}],
                                      dt.datetime(2026, 11, 27, 7, 0, tzinfo=UTC))
    assert obs["icao"] == "KMCI" and obs["qnh_hpa"] == pytest.approx(1013.2, abs=0.1)


def test_local_conditions_uses_metar(monkeypatch):
    monkeypatch.setattr(atmosphere, "nearest_airports",
                        lambda lat, lon: [{"icao": "VOBL", "name": "Bengaluru", "dist_km": 30.0}])
    monkeypatch.setattr(atmosphere, "fetch_metar", lambda ids, t: atmosphere.parse_iem_csv(IEM_SAMPLE))
    c = atmosphere.local_conditions(12.97, 77.59, dt.datetime(2026, 11, 27, 6, 10, tzinfo=UTC))
    assert c["qnh_hpa"] == pytest.approx(1021.0, abs=0.1)
    assert c["temp_c"] == pytest.approx(27.0)
    assert c["geoid_n_m"] == pytest.approx(-86.3, abs=1.0)


def test_local_conditions_never_raises(monkeypatch):
    def boom(*a, **k):
        raise OSError("network down")
    monkeypatch.setattr(atmosphere, "nearest_airports", boom)
    c = atmosphere.local_conditions(12.97, 77.59, dt.datetime(2026, 11, 27, 6, 0, tzinfo=UTC))
    assert c["qnh_hpa"] is None and "network down" in c["notes"][0]
    assert c["geoid_n_m"] < -80  # the geoid is local data and still applies


# --- Corrections reach the tracks -------------------------------------------------

def _write_trace(folder, alt_geom_ft=3000, alt_baro_ft=3000):
    pts = []
    for k in range(30):
        # [dt, lat, lon, alt_baro, gs_kt, track, flags, vrate, details, source, alt_geom, geom_rate]
        pts.append([k * 5.0, 12.9 + k * 0.002, 77.5, alt_baro_ft, 110.0, 0.0, 0, 0, None, "adsb_icao",
                    alt_geom_ft, 0])
    doc = {"icao": "800abc", "r": "VT-ABC", "t": "C172", "desc": "CESSNA 172", "timestamp": 1795000000.0,
           "trace": pts}
    os.makedirs(os.path.join(folder, "bc"), exist_ok=True)
    with open(os.path.join(folder, "bc", "trace_full_800abc.json"), "w") as fh:
        json.dump(doc, fh)


def test_geoid_and_qnh_shift_track_altitudes(tmp_path):
    from afg.tracks import Flights
    _write_trace(str(tmp_path))
    args = (str(tmp_path),), "2026-11-18T00:00:00Z", "2026-11-19T12:00:00Z", (12.5, 13.5, 77.0, 78.0)
    base = Flights(adsb_cache.get_or_ingest_tracks(*args)["tracks_path"])
    corr = Flights(adsb_cache.get_or_ingest_tracks(*args, qnh_hpa=1021.0, geoid_n=-86.3)["tracks_path"])
    assert base.nflights == corr.nflights == 1
    # Geometric altitude is used when present: MSL = HAE - N, so N = -86.3 m lifts the track by ~86 m
    assert float(np.nanmean(corr.h) - np.nanmean(base.h)) == pytest.approx(86.3, abs=1.0)


# --- Gatekeeper -------------------------------------------------------------------

def _wav(path, x, fs=8000):
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes((x * 32767).astype(np.int16).tobytes())


def test_gatekeeper_sets_aside_flat_tone(tmp_path):
    fs, dur = 8000, 240
    t = np.arange(fs * dur) / fs
    rng = np.random.default_rng(1)
    env = np.clip((t - 60) / 10, 0, 1) * np.clip((180 - t) / 10, 0, 1)  # a steady fan/hum from 60 to 180 s
    x = 0.05 * env * np.sin(2 * np.pi * 120.0 * t) + rng.normal(0, 0.02, t.size)
    wav = tmp_path / "hum.wav"
    _wav(wav, x, fs)
    gk = ingest.run_gatekeeper(str(wav), str(tmp_path / "gk"))
    assert gk["passed"] is False
    assert not gk.get("event_paths")
    text = " ".join(gk["notes"]) + " " + gk["reason"]
    assert "flat" in text.lower() or "no acoustic" in text.lower()


def test_fit_notes_flag_vehicle_and_turn():
    fit = {"v": 20.0, "d": 100.0, "rms_left_hz": 3.0, "rms_right_hz": 1.0, "sigma_inflation": 1.0,
           "resid_corr_time": 3}
    cons = {"d_min": 80, "d_max": 130, "d_fit_min": 80, "d_fit_max": 120}
    notes = " ".join(ingest.fit_notes(fit, None, cons, corr=2.2))
    assert "ground vehicle" in notes and "speed < 25" in notes and "turned" in notes

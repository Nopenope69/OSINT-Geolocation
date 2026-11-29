"""Tests for input validation, time handling, metadata inference and the adsb.lol fetcher."""
import datetime as dt
import gzip
import io
import json
import os
import subprocess
import tarfile

import pytest
from fastapi.testclient import TestClient

from src import adsb_fetch, ingest, timeutil
from src.main import app

UTC = dt.timezone.utc


# --- timeutil ---------------------------------------------------------------------

def test_naive_time_uses_given_zone_not_utc():
    t = timeutil.parse_user_time("2026-09-08T14:30:00", "Asia/Kolkata")
    assert timeutil.to_iso_z(t) == "2026-09-08T09:00:00Z"


@pytest.mark.parametrize("value", ["2026-09-08T09:00:00Z", "2026-09-08T09:00:00+00:00",
                                   "2026-09-08T14:30:00+0530", "2026-09-08 14:30:00+05:30", "1788858000"])
def test_equivalent_times_agree(value):
    assert timeutil.to_iso_z(timeutil.parse_user_time(value, "UTC")) == "2026-09-08T09:00:00Z"


def test_datetime_local_without_seconds():
    t = timeutil.parse_user_time("2026-09-08T14:30", "Asia/Kolkata")
    assert timeutil.to_iso_z(t) == "2026-09-08T09:00:00Z"


def test_garbage_time_rejected():
    with pytest.raises(ValueError):
        timeutil.parse_user_time("yesterday afternoon", "UTC")
    with pytest.raises(ValueError):
        timeutil.get_tz("Mars/Olympus")


NOW = dt.datetime(2026, 11, 29, tzinfo=UTC)


def test_quicktime_creationdate_marks_start():
    info = timeutil.infer_recording_time({"com.apple.quicktime.creationdate": "2026-09-08T14:30:00+0530"},
                                         [], 600.0, now=NOW)
    assert info["found"] and info["source"] == "com.apple.quicktime.creationdate"
    assert info["rec_start_iso"] == "2026-09-08T09:00:00Z"
    assert info["rec_start_tol_s"] == 120.0


def test_creation_time_start_or_end_is_covered():
    info = timeutil.infer_recording_time({"creation_time": "2026-09-08T09:10:00.000000Z"}, [], 600.0, now=NOW)
    start = timeutil.parse_user_time(info["rec_start_iso"])
    tol = info["rec_start_tol_s"]
    stamp = timeutil.parse_user_time("2026-09-08T09:10:00Z")
    # Both readings (stamp = start, stamp = end) fall inside the tolerance
    assert abs((stamp - start).total_seconds()) <= tol
    assert abs((stamp - dt.timedelta(seconds=600) - start).total_seconds()) <= tol
    assert timeutil.parse_user_time(info["window_start_iso"]) < start
    assert timeutil.parse_user_time(info["window_end_iso"]) > stamp


@pytest.mark.parametrize("tags", [
    {"creation_time": "1970-01-01T00:00:00.000000Z"},
    {"creation_time": "1904-01-01T00:00:00Z"},
    {"creation_time": "2030-01-01T00:00:00Z"},
    {"date": "2026-09-08"},  # no zone
])
def test_implausible_or_zoneless_stamps_ignored(tags):
    assert timeutil.infer_recording_time(tags, [], 60.0, now=NOW)["found"] is False


def test_stream_tags_and_gps_tag_are_read():
    info = timeutil.infer_recording_time(
        {"com.apple.quicktime.location.ISO6709": "+28.6139+077.2090+215.000/"},
        [{"creation_time": "2026-09-08T09:00:00Z"}], 60.0, now=NOW)
    assert info["found"] and info["location"].startswith("+28.6139")


def test_probe_reads_real_container_timestamp(tmp_path):
    out = tmp_path / "clip.m4a"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=f=120:d=5", "-c:a", "aac",
                    "-metadata", "creation_time=2026-09-08T09:00:00Z", str(out)],
                   check=True, capture_output=True)
    meta = ingest.probe_media(str(out))
    info = timeutil.infer_recording_time(meta.raw_tags, meta.stream_tags, meta.duration_s, now=NOW)
    assert info["found"]
    assert abs((timeutil.parse_user_time(info["rec_start_iso"])
                - timeutil.parse_user_time("2026-09-08T09:00:00Z")).total_seconds()) < 10


# --- API validation ---------------------------------------------------------------

def _post(client, **data):
    files = {"file": ("a.wav", b"RIFF0000", "audio/wav")}
    base = {"adsb_provider": "local", "adsb_src": "/", "country": "india",
            "start_iso": "2026-09-08T10:00", "end_iso": "2026-09-08T12:00", "timezone": "Asia/Kolkata",
            "use_purpose": "osint_verification"}
    base.update(data)
    base = {k: v for k, v in base.items() if v is not None}
    return client.post("/api/jobs/upload", files=files, data=base)


@pytest.mark.parametrize("data,fragment", [
    ({"bbox": "1,2,abc,4", "country": None}, "numbers"),
    ({"bbox": "1,2", "country": None}, "lat_min"),
    ({"bbox": "10,5,70,80", "country": None}, "range"),
    ({"country": None}, "country or"),
    ({"country": "atlantis"}, "Unsupported"),
    ({"start_iso": "x"}, "start time"),
    ({"end_iso": None}, "both"),
    ({"start_iso": "2026-09-08T12:00", "end_iso": "2026-09-08T10:00"}, "after"),
    ({"end_iso": "2026-09-20T10:00"}, "limited"),
    ({"timezone": "Mars/Base"}, "timezone"),
    ({"adsb_src": "/definitely/not/here"}, "not found"),
    ({"adsb_provider": "carrier-pigeon"}, "adsb_provider"),
    ({"start_iso": None, "end_iso": None, "use_metadata_time": "false"}, "search window"),
    ({"use_purpose": None}, "out of scope"),
    ({"use_purpose": "stalking"}, "out of scope"),
    ({"purpose_note": "where does this streamer live"}, "out of scope"),
    ({"win_s": "10.0"}, "win_s"),
    ({"fmin": "500", "fmax": "200"}, "fmin/fmax"),
    ({"channel": "center"}, "channel"),
    ({"tmin": "20", "tmax": "10"}, "tmax"),
])
def test_upload_validation_returns_400(data, fragment):
    r = _post(TestClient(app), **data)
    assert r.status_code == 400, r.text
    assert fragment.lower() in r.json()["detail"].lower()


def test_same_filename_uploads_do_not_collide():
    client = TestClient(app)
    ids = [_post(client).json()["job_id"] for _ in range(2)]
    from src import worker
    paths = []
    for jid in ids:
        job = worker.get_job(jid)
        assert job is not None
        paths.append(job["params"]["media_path"])
    # media_path in params is the basename; the stored files live in distinct upload folders
    from src import config
    hits = [root for root, _, files in os.walk(config.UPLOADS_DIR) if "a.wav" in files]
    assert len(set(hits)) >= 2


# --- adsb.lol fetcher -------------------------------------------------------------

def _trace(hexid, lat, lon, base=1788854400.0):
    return {"icao": hexid, "timestamp": base, "trace": [[0.0, lat, lon, 3000, 120, 90, 0, 0, None, "adsb_icao"],
                                                         [10.0, lat + 0.01, lon + 0.01, 3000, 120, 90, 0]]}


def _tar_bytes(docs):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for d in docs:
            raw = gzip.compress(json.dumps(d).encode())
            info = tarfile.TarInfo(f"./traces/{d['icao'][-2:]}/trace_full_{d['icao']}.json")
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
        junk = tarfile.TarInfo("./heatmap/00.bin.ttf")
        junk.size = 3
        tf.addfile(junk, io.BytesIO(b"abc"))
    buf.seek(0)
    return buf


def test_filter_keeps_only_aircraft_in_area(tmp_path):
    docs = [_trace("800a01", 28.6, 77.2), _trace("a0b0c0", 40.0, -100.0), _trace("800b02", 12.9, 77.6)]
    stats = adsb_fetch.filter_tar_stream(_tar_bytes(docs), str(tmp_path), (6.5, 35.7, 68.0, 97.5))
    assert stats == {"aircraft_seen": 3, "aircraft_kept": 2, "bad_files": 0}
    kept = sorted(f for _, _, fs in os.walk(tmp_path) for f in fs)
    assert kept == ["trace_full_800a01.json", "trace_full_800b02.json"]
    # kept files stay gzip, which afg's readsb reader handles
    with open(tmp_path / "01" / "trace_full_800a01.json", "rb") as fh:
        assert fh.read(2) == b"\x1f\x8b"


def test_trace_matches_time_window():
    d = _trace("800a01", 28.6, 77.2, base=1000.0)
    box = (28.0, 29.0, 77.0, 78.0)
    assert adsb_fetch.trace_matches(d, box, 995.0, 1005.0)
    assert not adsb_fetch.trace_matches(d, box, 2000.0, 3000.0)


def test_days_covering_spans_midnight():
    t0 = dt.datetime(2026, 9, 8, 23, 0, tzinfo=UTC)
    t1 = dt.datetime(2026, 9, 9, 1, 0, tzinfo=UTC)
    assert adsb_fetch.days_covering(t0, t1) == [dt.date(2026, 9, 8), dt.date(2026, 9, 9)]


def test_short_clip_gatekeeper_graceful(tmp_path):
    import wave
    import numpy as np
    wav = str(tmp_path / "short.wav")
    with wave.open(wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(np.zeros(4000, dtype=np.int16).tobytes())  # 0.5 s < 1.0 s window
    gk = ingest.run_gatekeeper(wav, str(tmp_path / "gk"))
    assert gk["passed"] is False
    assert "too short" in gk["reason"].lower()


def test_audit_log_and_report_endpoint():
    from src import config
    client = TestClient(app)
    r = _post(client, purpose_note="OSINT test clip")
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    assert os.path.exists(config.AUDIT_LOG_PATH)
    rep = client.get(f"/api/jobs/{job_id}/report")
    assert rep.status_code == 200
    assert f"Acoustic Geolocation Report ({job_id})" in rep.text
    assert "Verification Checklist" in rep.text

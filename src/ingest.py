"""Step 1: Automated media ingestion, metadata extraction, and acoustic gatekeeper."""
import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from . import config  # noqa: F401 - ensures AFG_SCRIPTS_DIR is on sys.path
from afg import audio, physics  # noqa: E402
from afg.common import dump_json  # noqa: E402


@dataclass
class MediaMetadata:
    duration_s: float
    creation_time_utc: Optional[str] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    has_audio: bool = True
    raw_tags: Dict[str, Any] = field(default_factory=dict)
    stream_tags: List[Dict[str, Any]] = field(default_factory=list)


def probe_media(media_path: str) -> MediaMetadata:
    """Extract duration, creation_time, and audio stream info via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        media_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {res.stderr.strip()}")

    data = json.loads(res.stdout or "{}")
    fmt = data.get("format", {})
    tags = fmt.get("tags", {}) or {}
    audio_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]

    duration_s = float(fmt.get("duration") or 0.0)
    stream_tags = [s.get("tags") or {} for s in data.get("streams", [])]
    if not audio_streams:
        return MediaMetadata(duration_s=duration_s, has_audio=False, raw_tags=tags, stream_tags=stream_tags)

    st = audio_streams[0]
    creation = tags.get("creation_time") or (st.get("tags") or {}).get("creation_time")
    return MediaMetadata(
        duration_s=duration_s,
        creation_time_utc=creation,
        sample_rate=int(st["sample_rate"]) if st.get("sample_rate") else None,
        channels=int(st["channels"]) if st.get("channels") else None,
        has_audio=True,
        raw_tags=tags,
        stream_tags=stream_tags,
    )


def normalize_to_wav(media_path: str, out_wav: str, fs: int = 8000) -> str:
    """Convert any audio/video file to mono WAV at target sample rate using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i", media_path,
        "-vn",
        "-ac", "1",
        "-ar", str(fs),
        "-c:a", "pcm_s16le",
        out_wav,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=1800)
    if res.returncode != 0 or not os.path.exists(out_wav):
        raise RuntimeError(f"ffmpeg audio extraction failed: {res.stderr.strip()}")
    return out_wav


def run_gatekeeper(
    wav_path: str,
    workdir: str,
    max_events: int = 2,
    win_s: float = 1.0,
    hop_s: float = 0.2,
    fmin: float = 40.0,
    fmax: float = 400.0,
    temp_c: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute whitened spectrogram, detect Doppler candidates, trace Viterbi ridges, and fit parameters.

    Fails fast with passed=False if no plausible aircraft Doppler curves are detected,
    avoiding wasted ADS-B queries and grid compute.
    """
    os.makedirs(workdir, exist_ok=True)
    x, fs, _ = audio.load_audio(wav_path, fs=8000, channel="mix")
    spec = audio.compute_spectrogram(x, fs, win_s, hop_s, 20.0, 600.0, bg_window_s=120.0)
    spec_path = os.path.join(workdir, "rec.spec.npz")
    spec_png = os.path.join(workdir, "rec.png")
    audio.save_spec(spec, spec_path, wav_path)
    audio.plot_spec(
        spec, spec_png, 0.0, spec["duration"], 20.0, 600.0,
        title=f"{os.path.basename(wav_path)}  win={win_s}s hop={hop_s}s",
    )

    boxes, det_info = audio.detect_events(spec, fmin=fmin, fmax=fmax, return_info=True)
    boxes.sort(key=lambda e: e["t0"])
    dump_json(boxes, os.path.join(workdir, "boxes.json"))
    dump_json(det_info, os.path.join(workdir, "boxes.diag.json"))

    if not boxes:
        return {
            "passed": False,
            "reason": "No acoustic Doppler curves detected above background noise.",
            "spec_path": spec_path,
            "spec_png": spec_png,
            "duration_s": float(spec["duration"]),
            "detection_info": det_info,
            "boxes": [],
            "events": [],
        }

    # Consider a couple of spare detections so one implausible ridge does not cost the second flyover.
    # Candidates are numbered chronologically; the strongest plausible ones are kept afterwards.
    selected = sorted(boxes, key=lambda b: -b["score_z"])[: max_events + 2]
    selected.sort(key=lambda b: b["t0"])
    plausible: List[Dict[str, Any]] = []

    c = float(physics.sound_speed(temp_c)) if temp_c is not None else 343.0
    corr = float(np.sqrt(win_s / hop_s))
    event_paths: List[str] = []
    events_summary: List[Dict[str, Any]] = []

    for idx, box in enumerate(selected, start=1):
        trace_csv = os.path.join(workdir, f"e{idx}.csv")
        trace_png = os.path.join(workdir, f"e{idx}.png")
        fit_png = os.path.join(workdir, f"e{idx}.fit.png")
        event_json = os.path.join(workdir, f"e{idx}.json")

        t_tr, f_tr, s_tr = audio.trace_curve(
            spec,
            t0=box["t0"],
            t1=box["t1"],
            fmin=box["fmin"],
            fmax=box["fmax"],
            n_harm=3,
        )
        with open(trace_csv, "w", encoding="utf-8", newline="") as fh:
            fh.write(f"# win_s={spec['win_s']} hop_s={spec['hop_s']} spec={os.path.abspath(spec_path)}\n")
            fh.write("t,f,snr_db\n")
            for row in zip(t_tr, f_tr, s_tr):
                fh.write("%.3f,%.4f,%.2f\n" % row)

        audio.plot_spec(
            spec, trace_png, box["t0"], box["t1"], box["fmin"], box["fmax"],
            points=(t_tr, f_tr), title=f"trace e{idx}",
        )

        if t_tr.size < 6:
            events_summary.append({
                "name": f"e{idx}",
                "t0": box["t0"],
                "t1": box["t1"],
                "fmin": box["fmin"],
                "fmax": box["fmax"],
                "score_z": box["score_z"],
                "implausible": ["too few traced points"],
            })
            continue

        fit = physics.fit_linear(t_tr, f_tr, c=c, corr_factor=corr)
        split = physics.fit_split(t_tr, f_tr, fit, c=c, corr_factor=corr)
        cons = physics.search_constraints(fit, alt=split)
        implausible = physics.plausibility(fit)

        payload = {
            "name": f"e{idx}",
            "trace_csv": os.path.abspath(trace_csv),
            "fit": {k: v for k, v in fit.items() if k != "cov"},
            "fit_split": split,
            "constraints": cons,
            "half_span_s": float(max(fit["t_cpa_rx"] - t_tr.min(), t_tr.max() - fit["t_cpa_rx"])),
            "implausible": implausible,
        }
        dump_json(payload, event_json)

        tt = np.linspace(t_tr.min(), t_tr.max(), 400)
        ovs = [{"t": tt, "f": physics.doppler_linear(tt, fit["f0"], fit["v"], fit["d"], fit["t_cpa_rx"], c),
                "color": "cyan", "label": "linear fit"}]
        if split:
            ovs.append({"t": tt, "f": physics.doppler_split(
                tt, split["f0"], split["v_in"], split["v_out"], split["d"], split["t_cpa_rx"], c),
                "color": "orange", "label": "split fit"})
        audio.plot_spec(
            spec, fit_png, float(t_tr.min() - 10), float(t_tr.max() + 10),
            float(f_tr.min() - 5), float(f_tr.max() + 5),
            points=(t_tr, f_tr), overlays=ovs,
            title=f"fit e{idx}: f0={fit['f0']:.1f}Hz v={fit['v']:.1f}m/s d={fit['d']:.0f}m",
        )

        if not implausible:
            plausible.append({"path": event_json, "score_z": box["score_z"], "t0": box["t0"], "name": f"e{idx}"})

        events_summary.append({
            "name": f"e{idx}",
            "t0": box["t0"],
            "t1": box["t1"],
            "fmin": box["fmin"],
            "fmax": box["fmax"],
            "score_z": box["score_z"],
            "t_cpa_rx": fit.get("t_cpa_rx"),
            "f0": fit.get("f0"),
            "v_ms": fit.get("v"),
            "d_m": fit.get("d"),
            "k": fit.get("k"),
            "implausible": implausible,
            "event_json": event_json,
            "trace_png": trace_png,
            "fit_png": fit_png,
        })

    chosen = sorted(plausible, key=lambda p: -p["score_z"])[:max_events]
    chosen.sort(key=lambda p: p["t0"])
    event_paths = [p["path"] for p in chosen]
    chosen_names = {p["name"] for p in chosen}
    for ev in events_summary:
        ev["selected"] = ev["name"] in chosen_names

    if not event_paths:
        return {
            "passed": False,
            "reason": "Detected candidate ridges, but all failed physical Doppler plausibility checks.",
            "spec_path": spec_path,
            "spec_png": spec_png,
            "duration_s": float(spec["duration"]),
            "detection_info": det_info,
            "boxes": boxes,
            "events": events_summary,
        }

    return {
        "passed": True,
        "reason": f"Detected {len(event_paths)} plausible Doppler event(s).",
        "spec_path": spec_path,
        "spec_png": spec_png,
        "duration_s": float(spec["duration"]),
        "detection_info": det_info,
        "boxes": boxes,
        "events": events_summary,
        "event_paths": event_paths,
    }

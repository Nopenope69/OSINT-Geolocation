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


def _overlap_frac(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    return inter / max(b1 - b0, 1e-9)


def _split_merged(spec, box: Dict[str, Any], fmin: float, fmax: float, fine_cache: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Re-detect a warned box with short windows (upstream: detect --window 20 --step 5).

    Returns clean descending sub-events inside the box, or [] if the finer pass does not separate it.
    """
    if "events" not in fine_cache:
        try:
            fine_cache["events"] = audio.detect_events(spec, fmin=fmin, fmax=fmax, win_s=20.0, step_s=5.0)
        except Exception:  # noqa: BLE001 - a failed refinement just keeps the original box
            fine_cache["events"] = []
    subs = [e for e in fine_cache["events"]
            if e.get("trend", "descending") == "descending" and not e.get("warnings")
            and _overlap_frac(box["t0"], box["t1"], e["t0"], e["t1"]) >= 0.6]
    return subs if len(subs) >= 2 else []


def fit_notes(fit: Dict[str, Any], split: Optional[Dict[str, Any]], cons: Dict[str, Any], corr: float) -> List[str]:
    """The diagnostic notes upstream `afg_cli.py fit` prints, so the UI shows the same warnings."""
    notes: List[str] = []
    rr = fit.get("rms_right_hz") or 0.0
    asym = (fit.get("rms_left_hz") or 0.0) / rr if rr else float("nan")
    if np.isfinite(asym) and (asym > 2 or asym < 0.5):
        notes.append("left/right residual asymmetry: the aircraft probably turned or changed speed")
    if split and abs(split["v_out"] - split["v_in"]) > 0.08 * fit["v"]:
        notes.append(f"approach/recede speeds differ ({split['v_in']:.0f} vs {split['v_out']:.0f} m/s): speed or "
                     "climb changed during the pass; v and d are individually biased, k = v²/d still holds")
    if fit.get("sigma_inflation", 0) > 1.2 * corr:
        notes.append(f"residuals stay correlated over {fit.get('resid_corr_time', 0):.0f} points (turn, power change "
                     "or a trace along a wrong path): uncertainties widened")
    if cons.get("d_fit_max") and (cons["d_max"] > 3 * cons["d_fit_max"] or cons["d_min"] < cons["d_fit_min"] / 3):
        notes.append(f"search distance window {cons['d_min']:.0f}-{cons['d_max']:.0f} m follows from the speed and k "
                     "windows rather than the distance fit, so distance is only loosely constrained")
    if fit["d"] < 150:
        notes.append("very small CPA distance: could be a ground vehicle or drone, not an aircraft")
    if fit["v"] < 25:
        notes.append("speed < 25 m/s: likely road vehicle, boat, drone or hovering helicopter")
    return notes


def run_gatekeeper(
    wav_path: str,
    workdir: str,
    max_events: int = 2,
    win_s: float = 1.0,
    hop_s: float = 0.2,
    fmin: float = 40.0,
    fmax: float = 400.0,
    temp_c: Optional[float] = None,
    channel: str = "mix",
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    no_monotone: bool = False,
) -> Dict[str, Any]:
    """Compute whitened spectrogram, detect Doppler candidates, trace Viterbi ridges, and fit parameters.

    Follows the upstream detector's judgement: flat tones are set aside (a fly-over always falls in
    frequency; rising ones are already rejected by detect), boxes flagged as holding more than one pass
    are re-detected with short windows and split, and warned boxes that cannot be split rank below clean
    ones. Fails fast with passed=False when nothing plausible remains.
    """
    os.makedirs(workdir, exist_ok=True)
    x, fs, _ = audio.load_audio(wav_path, fs=8000, channel=channel)
    spec_path = os.path.join(workdir, "rec.spec.npz")
    spec_png = os.path.join(workdir, "rec.png")
    try:
        spec = audio.compute_spectrogram(x, fs, win_s, hop_s, 20.0, 600.0, bg_window_s=120.0)
    except ValueError as exc:
        dur = float(len(x) / fs) if fs else 0.0
        return {
            "passed": False,
            "reason": f"Audio too short ({dur:.2f} s) for {win_s:g} s analysis window: {exc}",
            "spec_path": None,
            "spec_png": None,
            "duration_s": dur,
            "detection_info": {"status": "insufficient", "reasons": [str(exc)], "rejected": [], "short_hits": []},
            "boxes": [],
            "events": [],
            "notes": [f"audio duration {dur:.2f} s is shorter than the {win_s:g} s window"],
        }
    audio.save_spec(spec, spec_path, wav_path)
    audio.plot_spec(
        spec, spec_png, 0.0, spec["duration"], 20.0, 600.0,
        title=f"{os.path.basename(wav_path)}  win={win_s}s hop={hop_s}s",
    )

    boxes, det_info = audio.detect_events(spec, fmin=fmin, fmax=fmax, return_info=True)
    boxes.sort(key=lambda e: e["t0"])
    dump_json(boxes, os.path.join(workdir, "boxes.json"))
    dump_json(det_info, os.path.join(workdir, "boxes.diag.json"))

    notes: List[str] = [f"detection status: {det_info.get('status')}"] + list(det_info.get("reasons", []))
    if det_info.get("short_hits"):
        notes.append(f"{len(det_info['short_hits'])} short tonal hit(s) below min_dur were seen; "
                     "inspect the spectrogram or try a smaller win_s/hop_s")
    for r in det_info.get("rejected", []):
        notes.append(f"set aside a rising tone at {r.get('core_t0', 0):.0f}-{r.get('core_t1', 0):.0f} s (not a fly-over)")

    def _fail(reason: str, events=None) -> Dict[str, Any]:
        return {"passed": False, "reason": reason, "spec_path": spec_path, "spec_png": spec_png,
                "duration_s": float(spec["duration"]), "detection_info": det_info, "boxes": boxes,
                "events": events or [], "notes": notes}

    if not boxes:
        return _fail("No acoustic Doppler curves detected above background noise.")

    # 1) Honour the trend label: only descending ridges can be fly-overs.
    candidates: List[Dict[str, Any]] = []
    set_aside: List[Dict[str, Any]] = []
    fine_cache: Dict[str, Any] = {}
    for b in boxes:
        if b.get("trend", "descending") != "descending":
            # Upstream keeps 'flat' ridges (a distant or partial pass looks flat too) but they cannot be told
            # apart from fans or hum, so they only fill a slot when too few descending ridges exist.
            set_aside.append({**b, "why": "flat tone: no clear Doppler fall; used only as a last resort"})
            continue
        if b.get("warnings"):
            subs = _split_merged(spec, b, fmin, fmax, fine_cache)
            if subs:
                notes.append(f"split the box at {b['t0']:.0f}-{b['t1']:.0f} s into {len(subs)} passes "
                             "(finer detection window)")
                candidates.extend({**sb, "split_from": [b["t0"], b["t1"]]} for sb in subs)
                continue
        candidates.append(b)
    for sa in set_aside:
        notes.append(f"set aside {sa['t0']:.0f}-{sa['t1']:.0f} s: {sa['why']}")

    def tier(b: Dict[str, Any]) -> int:
        return 2 if b.get("trend", "descending") != "descending" else (1 if b.get("warnings") else 0)

    if len(candidates) < max_events:
        candidates.extend(set_aside)

    # 2) Rank: clean descending, then warned, then flat; strongest first within a tier. Keep two spares.
    ranked = sorted(candidates, key=lambda b: (tier(b), -b["score_z"]))
    selected = ranked[: max_events + 2]
    selected.sort(key=lambda b: b["t0"])

    c = float(physics.sound_speed(temp_c)) if temp_c is not None else 343.0
    corr = float(np.sqrt(win_s / hop_s))
    events_summary: List[Dict[str, Any]] = []
    plausible: List[Dict[str, Any]] = []

    for idx, box in enumerate(selected, start=1):
        name = f"e{idx}"
        trace_csv = os.path.join(workdir, f"{name}.csv")
        trace_png = os.path.join(workdir, f"{name}.png")
        fit_png = os.path.join(workdir, f"{name}.fit.png")
        event_json = os.path.join(workdir, f"{name}.json")
        ev_notes = list(box.get("warnings") or [])

        t_tr, f_tr, s_tr = audio.trace_curve(spec, t0=box["t0"], t1=box["t1"], fmin=box["fmin"],
                                             fmax=box["fmax"], n_harm=3, monotone=not no_monotone)
        cover = float(t_tr.max() - t_tr.min()) / max(box["t1"] - box["t0"], 1e-9) if t_tr.size else 0.0
        if not no_monotone and cover < 0.5:
            # Upstream hint: a turning or accelerating aircraft can rise before it falls
            t2, f2, s2 = audio.trace_curve(spec, t0=box["t0"], t1=box["t1"], fmin=box["fmin"],
                                           fmax=box["fmax"], n_harm=3, monotone=False)
            if t2.size > t_tr.size:
                t_tr, f_tr, s_tr = t2, f2, s2
                ev_notes.append(f"trace covered {cover:.0%} of the box; re-traced allowing rising pitch")
            else:
                ev_notes.append(f"trace covers only {cover:.0%} of the box")

        with open(trace_csv, "w", encoding="utf-8", newline="") as fh:
            fh.write(f"# win_s={spec['win_s']} hop_s={spec['hop_s']} spec={os.path.abspath(spec_path)}\n")
            fh.write("t,f,snr_db\n")
            for row in zip(t_tr, f_tr, s_tr):
                fh.write("%.3f,%.4f,%.2f\n" % row)
        audio.plot_spec(spec, trace_png, box["t0"], box["t1"], box["fmin"], box["fmax"],
                        points=(t_tr, f_tr), title=f"trace {name}")

        t_fit, f_fit = t_tr, f_tr
        if tmin is not None or tmax is not None:
            mask = np.ones(t_tr.size, dtype=bool)
            if tmin is not None:
                mask &= t_tr >= tmin
            if tmax is not None:
                mask &= t_tr <= tmax
            t_fit, f_fit = t_tr[mask], f_tr[mask]
            ev_notes.append(f"fitted time slice [{tmin if tmin is not None else '-inf'}, "
                            f"{tmax if tmax is not None else '+inf'}] s ({t_fit.size}/{t_tr.size} pts)")

        base = {"name": name, "t0": box["t0"], "t1": box["t1"], "fmin": box["fmin"], "fmax": box["fmax"],
                "score_z": box["score_z"], "trend": box.get("trend"), "drop_pct": box.get("drop_pct"),
                "split_from": box.get("split_from"), "warned": bool(box.get("warnings"))}
        if t_fit.size < 6:
            events_summary.append({**base, "implausible": ["too few traced points"], "notes": ev_notes})
            continue

        try:
            fit = physics.fit_linear(t_fit, f_fit, c=c, corr_factor=corr)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            # e.g. "traced curve does not decrease in frequency": not a single fly-by
            events_summary.append({**base, "implausible": [f"fit failed: {exc}"], "notes": ev_notes,
                                   "trace_png": trace_png})
            continue
        split = physics.fit_split(t_fit, f_fit, fit, c=c, corr_factor=corr)
        # Upstream: relative sound-speed uncertainty 0.04 by default, 0.01 when the temperature is known
        cons = physics.search_constraints(fit, c_rel_uncert=0.01 if temp_c is not None else 0.04, alt=split)
        implausible = physics.plausibility(fit)
        ev_notes.extend(fit_notes(fit, split, cons, corr))

        payload = {
            "name": name,
            "trace_csv": os.path.abspath(trace_csv),
            "fit": {k: v for k, v in fit.items() if k != "cov"},
            "fit_split": split,
            "constraints": cons,
            "half_span_s": float(max(fit["t_cpa_rx"] - t_tr.min(), t_tr.max() - fit["t_cpa_rx"])),
            "notes": ev_notes,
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
            title=f"fit {name}: f0={fit['f0']:.1f}Hz v={fit['v']:.1f}m/s d={fit['d']:.0f}m",
        )

        if not implausible:
            vehicle = fit["d"] < 150 or fit["v"] < 25
            plausible.append({"path": event_json, "score_z": box["score_z"], "t0": box["t0"], "name": name,
                              "rank": (max(tier(box), 1 if vehicle else 0), -box["score_z"])})

        events_summary.append({
            **base,
            "t_cpa_rx": fit.get("t_cpa_rx"),
            "f0": fit.get("f0"),
            "v_ms": fit.get("v"),
            "d_m": fit.get("d"),
            "k": fit.get("k"),
            "implausible": implausible,
            "notes": ev_notes,
            "event_json": event_json,
            "trace_png": trace_png,
            "fit_png": fit_png,
        })

    chosen = sorted(plausible, key=lambda p: p["rank"])[:max_events]
    chosen.sort(key=lambda p: p["t0"])
    event_paths = [p["path"] for p in chosen]
    chosen_names = {p["name"] for p in chosen}
    for ev in events_summary:
        ev["selected"] = ev["name"] in chosen_names

    if not event_paths:
        only_flat = all(tier(b) == 2 for b in selected)
        return _fail("Only flat tones were found, and none fits a fly-over's falling pitch." if only_flat else
                     "Detected candidate ridges, but all failed physical Doppler plausibility checks.",
                     events_summary)
    if any(tier(b) == 2 for b in selected if f"e{selected.index(b) + 1}" in chosen_names):
        notes.append("a flat ridge was used because too few falling ones were found: treat the result with care")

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
        "notes": notes,
    }

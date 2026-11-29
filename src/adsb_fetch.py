"""Automatic ADS-B trace download from the adsb.lol open-data archive (ODbL 1.0).

adsb.lol publishes one GitHub release per UTC day per readsb instance
(github.com/adsblol/globe_history_YYYY, tags like v2026.11.27-planes-readsb-prod-0). Each release is a
tar (sometimes split into .tar.aa/.tar.ab) of readsb `traces/xx/trace_full_<hex>.json` files, roughly
3 GB per day. There is no per-region index, so the whole day is streamed once, every aircraft file is
checked against the area of interest, and only matching files are written to disk. The filtered folder
is cached and reused by later jobs covering the same day and area.
"""
import datetime as dt
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

from . import config

REPO_FMT = "adsblol/globe_history_{year}"
INSTANCES = ("prod-0", "prod-1", "staging-0")
API = "https://api.github.com"
USER_AGENT = "osint-geolocation/0.2 (+adsb.lol open data)"

Bbox = Tuple[float, float, float, float]
Progress = Callable[[str], None]


class FetchError(RuntimeError):
    pass


def _request(url: str, accept: str = "application/vnd.github+json") -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT, "Accept": accept}
    token = os.environ.get("GITHUB_TOKEN")
    if token and url.startswith(API):
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def find_release(day: dt.date) -> Dict:
    """Pick the most complete release for `day` (instances can differ a lot in size)."""
    repo = REPO_FMT.format(year=day.year)
    best = None
    for inst in INSTANCES:
        tag = f"v{day:%Y.%m.%d}-planes-readsb-{inst}"
        try:
            with urllib.request.urlopen(_request(f"{API}/repos/{repo}/releases/tags/{tag}"), timeout=30) as r:
                rel = json.load(r)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            if exc.code == 403:
                raise FetchError("GitHub API rate limit hit; set GITHUB_TOKEN and retry") from exc
            raise
        assets = sorted(
            [a for a in rel.get("assets", []) if ".tar" in a["name"]], key=lambda a: a["name"]
        )
        size = sum(a["size"] for a in assets)
        if assets and (best is None or size > best["size"]):
            best = {"tag": tag, "repo": repo, "size": size,
                    "urls": [a["browser_download_url"] for a in assets]}
    if best is None:
        today = dt.datetime.now(dt.timezone.utc).date()
        hint = (" adsb.lol publishes each day a few hours after it ends (UTC)." if day >= today - dt.timedelta(days=1)
                else "")
        raise FetchError(f"No adsb.lol archive found for {day.isoformat()}.{hint}")
    return best


class _ConcatStream:
    """Read several HTTP downloads back to back as one stream (for split .tar.aa/.tar.ab parts)."""

    def __init__(self, urls: List[str], progress: Optional[Progress], total: int):
        self.urls = list(urls)
        self.cur = None
        self.read_bytes = 0
        self.total = total
        self.progress = progress
        self._last_report = 0.0

    def _open_next(self) -> bool:
        if self.cur is not None:
            self.cur.close()
        if not self.urls:
            self.cur = None
            return False
        self.cur = urllib.request.urlopen(_request(self.urls.pop(0), accept="application/octet-stream"), timeout=120)
        return True

    def read(self, n: int = -1) -> bytes:
        if self.cur is None and not self._open_next():
            return b""
        out = bytearray()
        while n < 0 or len(out) < n:
            chunk = self.cur.read(-1 if n < 0 else n - len(out))
            if not chunk:
                if not self._open_next():
                    break
                continue
            out += chunk
        self.read_bytes += len(out)
        now = time.time()
        if self.progress and now - self._last_report > 15:
            self._last_report = now
            pct = 100.0 * self.read_bytes / max(self.total, 1)
            self.progress(f"adsb.lol download {self.read_bytes / 2**30:.2f}/{self.total / 2**30:.2f} GiB ({pct:.0f}%)")
        return bytes(out)

    def close(self):
        if self.cur is not None:
            self.cur.close()


def trace_matches(doc: Dict, bbox: Bbox, t0: Optional[float] = None, t1: Optional[float] = None) -> bool:
    """True if any trace point falls inside bbox (and inside [t0, t1] when given)."""
    lat_min, lat_max, lon_min, lon_max = bbox
    base = float(doc.get("timestamp") or 0.0)
    for p in doc.get("trace") or ():
        try:
            lat, lon = p[1], p[2]
        except (IndexError, TypeError):
            continue
        if lat is None or lon is None:
            continue
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            if t0 is None:
                return True
            t = base + float(p[0])
            if t0 <= t <= t1:
                return True
    return False


def filter_tar_stream(fileobj, out_dir: str, bbox: Bbox, progress: Optional[Progress] = None) -> Dict[str, int]:
    """Stream a readsb globe_history tar, writing only aircraft files that touch bbox."""
    stats = {"aircraft_seen": 0, "aircraft_kept": 0, "bad_files": 0}
    with tarfile.open(fileobj=fileobj, mode="r|") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = os.path.basename(member.name)
            if not name.startswith("trace_full_"):
                continue
            raw = tf.extractfile(member).read()
            stats["aircraft_seen"] += 1
            try:
                body = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
                doc = json.loads(body)
            except (OSError, ValueError):
                stats["bad_files"] += 1
                continue
            if not trace_matches(doc, bbox):
                continue
            sub = os.path.join(out_dir, os.path.basename(os.path.dirname(member.name)) or "xx")
            os.makedirs(sub, exist_ok=True)
            with open(os.path.join(sub, name), "wb") as fh:
                fh.write(raw)  # keep original (gzipped) bytes; afg's reader detects gzip
            stats["aircraft_kept"] += 1
            if progress and stats["aircraft_seen"] % 20000 == 0:
                progress(f"adsb.lol filter: {stats['aircraft_kept']}/{stats['aircraft_seen']} aircraft in area so far")
    return stats


def _area_key(bbox: Bbox) -> str:
    return hashlib.sha256(",".join(f"{v:.2f}" for v in bbox).encode()).hexdigest()[:12]


def fetch_day(day: dt.date, bbox: Bbox, buffer_deg: float = 0.5, progress: Optional[Progress] = None) -> str:
    """Return a folder of readsb traces for `day` limited to bbox (+buffer), downloading if needed."""
    area = (bbox[0] - buffer_deg, bbox[1] + buffer_deg, bbox[2] - buffer_deg, bbox[3] + buffer_deg)
    root = os.path.join(config.ADSB_RAW_DIR, "adsblol", day.isoformat())
    final_dir = os.path.join(root, _area_key(area))
    done_flag = os.path.join(final_dir, "_complete.json")
    if os.path.exists(done_flag):
        if progress:
            progress(f"adsb.lol {day.isoformat()}: using cached area extract")
        return final_dir

    rel = find_release(day)
    if progress:
        progress(f"adsb.lol {day.isoformat()}: streaming {rel['tag']} ({rel['size'] / 2**30:.1f} GiB, "
                 "filtered to the search area as it downloads)")
    tmp_dir = final_dir + f".partial-{os.getpid()}-{int(time.time())}"
    os.makedirs(tmp_dir, exist_ok=True)
    stream = _ConcatStream(rel["urls"], progress, rel["size"])
    try:
        stats = filter_tar_stream(stream, tmp_dir, area, progress)
    except (tarfile.ReadError, OSError, urllib.error.URLError) as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise FetchError(f"adsb.lol download for {day.isoformat()} was interrupted after "
                         f"{stream.read_bytes / 2**30:.2f} GiB ({exc}); run the job again to retry") from exc
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        stream.close()
    stats.update({"release": rel["tag"], "area": list(area), "fetched_at": time.time()})
    with open(os.path.join(tmp_dir, "_complete.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    if os.path.exists(final_dir):  # another job finished first
        shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        os.replace(tmp_dir, final_dir)
    if progress:
        progress(f"adsb.lol {day.isoformat()}: kept {stats['aircraft_kept']} of {stats['aircraft_seen']} aircraft")
    return final_dir


def days_covering(t0: dt.datetime, t1: dt.datetime) -> List[dt.date]:
    d, last, out = t0.astimezone(dt.timezone.utc).date(), t1.astimezone(dt.timezone.utc).date(), []
    while d <= last:
        out.append(d)
        d += dt.timedelta(days=1)
    return out


def fetch_window(t0: dt.datetime, t1: dt.datetime, bbox: Bbox, progress: Optional[Progress] = None) -> List[str]:
    return [fetch_day(day, bbox, progress=progress) for day in days_covering(t0, t1)]

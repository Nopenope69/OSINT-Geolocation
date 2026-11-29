"""Configuration and paths for the automated Doppler geolocation service."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AFG_SCRIPTS_DIR = os.path.join(
    BASE_DIR, "audio-flyover-geolocation", "skills", "en", "audio-flyover-geolocation", "scripts"
)
AFG_CLI_PATH = os.path.join(AFG_SCRIPTS_DIR, "afg_cli.py")

if AFG_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, AFG_SCRIPTS_DIR)

# Override with OSINT_DATA_DIR to keep job data and caches off cloud-synced folders (iCloud Desktop).
DATA_DIR = os.environ.get("OSINT_DATA_DIR") or os.path.join(BASE_DIR, "data")
JOBS_DIR = os.path.join(DATA_DIR, "jobs")
ADSB_CACHE_DIR = os.path.join(DATA_DIR, "adsb_cache")
DEM_CACHE_DIR = os.path.join(DATA_DIR, "dem_cache")
ADSB_RAW_DIR = os.path.join(DATA_DIR, "adsb_raw")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
AUDIT_LOG_PATH = os.path.join(DATA_DIR, "audit.jsonl")

# Upper bounds so a hung ffmpeg/search cannot hold a worker slot forever (seconds).
SUBPROCESS_TIMEOUT_S = int(os.environ.get("OSINT_SUBPROCESS_TIMEOUT_S", "3600"))
MAX_WINDOW_HOURS = 72
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

for d in (DATA_DIR, JOBS_DIR, ADSB_CACHE_DIR, DEM_CACHE_DIR, ADSB_RAW_DIR, UPLOADS_DIR):
    os.makedirs(d, exist_ok=True)

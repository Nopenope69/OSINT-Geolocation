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

DATA_DIR = os.path.join(BASE_DIR, "data")
JOBS_DIR = os.path.join(DATA_DIR, "jobs")
ADSB_CACHE_DIR = os.path.join(DATA_DIR, "adsb_cache")
DEM_CACHE_DIR = os.path.join(DATA_DIR, "dem_cache")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

for d in (DATA_DIR, JOBS_DIR, ADSB_CACHE_DIR, DEM_CACHE_DIR):
    os.makedirs(d, exist_ok=True)

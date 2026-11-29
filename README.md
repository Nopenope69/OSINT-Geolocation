# Acoustic Fly-over Geolocation (Automated Product)

An automated OSINT web application and FastAPI worker wrapping [AlanBacker/audio-flyover-geolocation](https://github.com/AlanBacker/audio-flyover-geolocation) to geolocate audio/video recordings from background aircraft Doppler curves.

## 5-Stage Automated Pipeline
1. **Media Ingestion (`src/ingest.py`)**: Extracts metadata (`ffprobe`) and normalizes audio to 8 kHz mono WAV (`ffmpeg`).
2. **Acoustic Gatekeeper (`src/ingest.py`)**: Computes whitened spectrograms, detects Doppler curves, traces ridges via Viterbi, and fails fast if no plausible aircraft curves exist.
3. **ADS-B Track Cache (`src/adsb_cache.py`)**: SQLite-indexed `.npz` track cache over `adsb-ingest` (supports `readsb` JSON traces, ADS-B Exchange, OpenSky, and CSVs).
4. **Elevation Model (`src/dem_cache.py`)**: Copernicus 30m DEM tile caching with automatic constant-elevation fallback.
5. **Async Worker & MapLibre GL UI (`src/worker.py`, `src/main.py`, `src/static/index.html`)**: Background job execution, emission-time scoring, and an interactive MapLibre GL dashboard with heatmap, matched flight tracks, and spectrogram verification.

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.main:app --reload
```
Open `http://127.0.0.1:8000` and click **Run Blind Test** (or upload your own recording + ADS-B traces).

## Tests
```bash
pytest -v
```

# Acoustic Fly-over Geolocation (Automated OSINT Product)

An automated, minimal-input acoustic aircraft geolocation web application and FastAPI worker built around [AlanBacker/audio-flyover-geolocation](https://github.com/AlanBacker/audio-flyover-geolocation).

## Automated Pipeline

Upload a recording and click **Start Analysis** (India is selected by default). The backend automatically executes:

1. **Media Ingestion & Metadata Intelligence (`src/ingest.py`, `src/timeutil.py`)**: Normalizes audio via `ffmpeg`, inspects timestamps/GPS tags, flags re-encoded/WhatsApp/Telegram clips, and only prompts for a time window when metadata is missing or unreliable.
2. **Acoustic Gatekeeper (`src/ingest.py`)**: Computes whitened spectrograms, honors `descending` vs `flat` ridge labels, splits merged passes, and runs Viterbi tracing + Doppler fitting.
3. **ADS-B Provider Abstraction & Coverage Intelligence (`src/adsb_providers.py`, `src/adsb_cache.py`, `src/coverage.py`)**: Fetches `adsb.lol` open archives automatically (with optional OpenSky Trino or local `readsb`/CSV), deduplicates/normalizes tracks, and scores regional ADS-B coverage.
4. **Country-Wide Geographic Discovery (`src/country_finder.py`)**: Discovers candidate ~70 km regions across India using multi-flyover ΔT intersections (2+ events) or clock-aligned single-event corridors (preserving strip/mirror ambiguity).
5. **Candidate-Specific Atmospheric & Radiosonde Intelligence (`src/atmosphere.py`, `src/radiosonde.py`)**: Computes EGM96 geoid undulation, selects nearby NOAA IGRA / IMD radiosonde soundings, queries Open-Meteo / ERA5 pressure levels, and reads nearest-airport METAR QNH/temperature.
6. **Terrain Intelligence (`src/dem_cache.py`)**: Automatically fetches and caches Copernicus GLO-30 DEM tiles (EGM2008 MSL), with optional non-commercial FABDEM support and soft terrain-horizon screening.
7. **Verification, Confidence & Reporting (`src/worker.py`, `src/main.py`, `src/static/index.html`)**: Produces an honest confidence assessment, interactive MapLibre GL overlays, and downloadable Markdown verification reports (`/api/jobs/{job_id}/report`).

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.main:app --reload
```
Open `http://127.0.0.1:8000`.

## Optional Environment Variables
- `GITHUB_TOKEN`: Raises GitHub API rate limits when querying `adsb.lol` daily release archives.
- `OSINT_DATA_DIR`: Store jobs, uploads, and caches outside cloud-synced folders.
- `OPENSKY_TRINO_USER` / `pyopensky`: Enables authorized OpenSky Trino historical queries.
- `OSINT_IMD_UPPER_AIR_URL` / `OSINT_IMD_API_KEY`: Authorized IMD upper-air radiosonde endpoint.
- `OSINT_ERA5_CACHE_DIR`: Directory of pre-downloaded ERA5 pressure-level JSONs.
- `OSINT_ALLOW_NONCOMMERCIAL_FABDEM=1`: Enable local FABDEM bare-earth tiles (non-commercial use only).

## Tests
```bash
PYTHONPATH=. pytest -q
```

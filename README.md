# Acoustic Fly-over Geolocation (Automated Product)

An automated OSINT web application and FastAPI worker wrapping [AlanBacker/audio-flyover-geolocation](https://github.com/AlanBacker/audio-flyover-geolocation) to geolocate audio/video recordings from background aircraft Doppler curves.

## 5-Stage Automated Pipeline
1. **Media Ingestion (`src/ingest.py`, `src/timeutil.py`)**: Extracts metadata (`ffprobe`), reads the recording time from the file's own tags when present, and normalizes audio to 8 kHz mono WAV (`ffmpeg`).
2. **Acoustic Gatekeeper (`src/ingest.py`)**: Computes whitened spectrograms, detects Doppler curves, traces ridges via Viterbi, and fails fast if no plausible aircraft curves exist.
3. **ADS-B Fetch + Track Cache (`src/adsb_fetch.py`, `src/adsb_cache.py`)**: Downloads the day's traces from the adsb.lol open archive automatically (or reads a local readsb folder / OpenSky or generic CSV), then builds a SQLite-indexed `.npz` track cache over `adsb-ingest`.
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

## Recording time

- If the file still has its timestamp (iPhone `com.apple.quicktime.creationdate`, MP4/MOV `creation_time`), the search window and recording clock are set automatically. Phones disagree on whether `creation_time` marks the start or the end of a clip, so the clock tolerance covers both.
- Times you type without an offset are read in the timezone you pick (the UI defaults to your computer's zone). They are never silently treated as UTC.
- Files re-shared through WhatsApp, Telegram or social media usually lose their timestamp; enter the window by hand for those.

## Altitude corrections

Slant distance to the aircraft is almost 1:1 sensitive to altitude error near overhead, so each search area gets its own datum before tracks are built:

- **Geoid height (EGM96, bundled):** ADS-B geometric altitude is height above the WGS84 ellipsoid; MSL = HAE − N. Over India N is strongly negative (about −53 m at Delhi, −86 m at Bangalore, −92 m at Chennai), so leaving it at 0 puts every aircraft that much too low.
- **QNH and temperature (METAR):** pressure altitudes are corrected with the altimeter setting from the nearest airport report within 200 km and 90 minutes (Iowa Environmental Mesonet archive; stations from OurAirports). The temperature also sets the speed of sound if you did not enter one.
- If the weather lookup fails, the job continues with 1013.25 hPa and says so in the log. You can also type a QNH yourself, or switch corrections off (the synthetic demo does, because the simulator writes uncorrected altitudes).

The geoid grid in `src/data/egm96-5.npz` comes from the MIT-licensed [`egm96`](https://github.com/xneural-org/egm96) package (see `src/data/egm96-LICENSE.txt`).

## Detector labels

The gatekeeper follows the upstream detector's judgement: rising tones are rejected, flat tones (fans, hum) are only used when too few falling ridges exist, and boxes flagged as holding two merged passes are re-detected with 20 s windows and split. The same fit warnings the upstream `fit` command prints (turns, speed changes, "probably a ground vehicle") appear in the job log.

## ADS-B data

- **adsb.lol (default)**: one archive per UTC day, about 3 GB, published a few hours after the day ends. The first job for a day streams the archive once and keeps only aircraft inside the chosen area (`data/adsb_raw/`); later jobs for the same day and area reuse it. Data licence: ODbL 1.0. Set `GITHUB_TOKEN` if you hit GitHub API rate limits.
- **Local**: a readsb `traces/` folder, an OpenSky `state_vectors_data4` CSV export, or a generic CSV (`hex,t,lat,lon,alt_m,gs_ms,track_deg`). Format is detected automatically.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OSINT_DATA_DIR` | `./data` | Jobs and caches. Point this outside iCloud-synced folders such as the Desktop. |
| `OSINT_SUBPROCESS_TIMEOUT_S` | `3600` | Upper bound for each ffmpeg/search/score step. |
| `GITHUB_TOKEN` | unset | Raises the GitHub API limit for adsb.lol release lookups. |

## Tests
```bash
pytest -v
```

# WindGust_NBM_AI
Trains basic machine learning with HRRR and NBM in order to suggest tweaks to current NBM wind gust forecasts at BTV climate sites

## Run the Python forecast script

Use Python 3.10 or newer in a virtual environment, then install the project
dependencies:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the script from the repository root:

```sh
python -m scripts.windgusttraining
```

To rebuild and persist a local training bundle (ignored by Git):

```sh
python -m scripts.windgusttraining --mode train
```

Local commands use `models/windgust_models.local.joblib` by default, so local
training does not alter the shared bundle committed by GitHub Actions. To use
the shared repository bundle explicitly, pass `--model-scope shared`.

To apply the local persisted models to a forecast without retraining:

```sh
python -m scripts.windgusttraining --mode forecast
```

The repository's GitHub Actions workflows run training weekly and forecast
generation daily. Both workflows use the shared
`models/windgust_models.joblib` bundle; training commits it, and the forecast
job checks out that latest bundle without running the historical training
downloads.

The weekly training workflow checks that the historical inputs produced
usable Day 1–2 and Day 3 models, generates a forecast from those newly trained
models, and validates the complete three-day output before committing the
bundle. The daily workflow validates the forecast rows and model bundle before
publication. Incomplete training or forecast output stops the workflow before
publication.

## Publish a static forecast report

The daily forecast workflow validates its output and publishes a static
dashboard to GitHub Pages, with CSV and JSON downloads. No webhook or Actions
secrets are required. The report is available at
`https://robertdhaynes-debug.github.io/WindGust_NBM_AI/` and
`https://robertdhaynes-debug.github.io/WindGust_NBM_AI/wind_gust_forecast.html`;
direct data links are `/forecast.csv` and `/forecast.json`.

The report also keeps a rolling 30-day forecast verification history at
`/verification.json`. Each daily run carries forward the raw NBM and
AI-adjusted percentiles that were published for each station and forecast
day. After the valid date, it matches the saved forecasts with the observed
peak gust from IEM's daily climate report and displays both percentile sets
along with each forecast's signed difference from the observation and the
AI-adjusted observation percentile band.
History is persisted through the published Pages file and older target dates
are removed as the window advances. If IEM has not published an observation
yet, the forecast remains pending and is checked again on a later run.

The workflow deploys with GitHub Pages. If Pages has not been enabled for the
repository, enable it under **Settings → Pages** and select **GitHub Actions**
as the build and deployment source.

To write the same structured output locally:

```sh
python -m scripts.windgusttraining --mode forecast --output-json forecast-payload.json
python -m scripts.update_forecast_verification \
  --forecast-json forecast-payload.json \
  --archive-json verification-history.json
python -m scripts.render_forecast_report \
  --forecast-json forecast-payload.json \
  --output-dir _site \
  --verification-json verification-history.json
```

The script fetches historical NBM, IEM, and HRRR data for the last 30 calendar
days in the current and previous five years to train its Day 1–2 correction
model. When the live deterministic or median NBM gust exceeds 25 kt, the
forecast uses a separate Day 1–2 model that gives twice the weight to
historical cases meeting the same deterministic-or-median condition; otherwise
it uses the general model. Day 3 uses the NBM
deterministic gust from the NBE bulletin and percentiles from NBP, with RRFS
F49–F72 peak gusts as a candidate model feature. RRFS-era NBM, RRFS, and
observed data are cached in the trained model bundle and extended from the
RRFS archive start date. The first training run backfills available RRFS
history; later runs fetch missing
dates and refresh the most recent week. The RRFS-input Day 3 model is enabled
only when a chronological held-out comparison beats the NBM-only model on
quantile pinball score; otherwise the NBM-only correction remains active. A
separately validated, bounded RRFS nudge is
available only when the RRFS-input model is not used. The report displays the
NBM deterministic forecast and its AI-adjusted value; RRFS remains an internal
Day 3 model input and is not shown as a separate deterministic forecast.
Adjusted percentiles use a quantile-delta mapping calibrated from
expanding-window out-of-sample
predictions. Its damping weight is selected on later held-out dates using
pinball loss and remains zero unless calibration improves on the base model.
At least 35% of the raw NBM percentile offsets are retained around the
calibrated median, including for existing bundles without QDM metadata. The
calibration is saved with the weekly trained model bundle, and final
percentiles are projected to nondecreasing order. The script requires internet
access and may take a while because of the weather data it downloads. This is a
full data run, not a lightweight smoke test.

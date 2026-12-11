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

## Send forecast rows to Google Apps Script

The daily forecast workflow can POST structured Day 1–3 station rows to an
Apps Script web app. Copy [google-apps-script/Code.gs](./google-apps-script/Code.gs)
into your Apps Script project, then set the `SPREADSHEET_ID` and
`WEBHOOK_TOKEN` script properties under **Project Settings**. Deploy it as a
Web app that executes as you and is accessible to anyone with the URL; the
token is checked by the script before it writes to the sheet.

In the repository's **Settings → Secrets and variables → Actions**, add:

- `APPS_SCRIPT_WEBHOOK_URL`: the deployed web app URL.
- `APPS_SCRIPT_TOKEN`: the same long, random token set in Apps Script.

When both secrets are set, the daily workflow sends the forecast rows and
checks the Apps Script JSON response. If neither secret is set, delivery is
skipped with a workflow notice. The JSON includes `generated_at_utc` and a
`forecasts` array with station, forecast date/day, gust percentiles, and any
available adjusted or RRFS values.

To write the same structured output locally:

```sh
python -m scripts.windgusttraining --mode forecast --output-json forecast-payload.json
```

The script fetches historical NBM, IEM, and HRRR data for the last 21 calendar
days in the current and previous five years to train its Day 1–2 correction
model. When a live deterministic NBM gust exceeds 25 kt, the forecast uses a
separate Day 1–2 model that gives twice the weight to historical cases above
that threshold; otherwise it uses the general model. Day 3 uses a separate
NBM-only correction trained at the matching forecast lead. RRFS is evaluated
as a separate, bounded nudge and is applied
only when a time-ordered held-out check improves the NBM-only median forecast;
otherwise its raw peak gust is shown separately. The script requires internet
access and may take a while because of the weather data it downloads. This is a
full data run, not a lightweight smoke test.

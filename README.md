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

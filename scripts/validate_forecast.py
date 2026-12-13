"""Validate trained model bundles and structured forecast output."""

import argparse
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib


EXPECTED_STATIONS = frozenset({'BTV', 'RUT', 'MPV', 'SLK', 'MSS', 'PBG'})
PERCENTILES = ('10th', '25th', 'Median', '75th', '90th')
REQUIRED_TRAINING_COUNTS = {
    'nbm_records': 1,
    'observation_records': 1,
    'hrrr_records': 1,
    'day1_2_samples': 11,
    'day3_nbm_records': 1,
    'day3_samples': 11,
}


def _validate_timestamp(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name} must be a non-empty ISO 8601 timestamp')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as error:
        raise ValueError(f'{name} must be a non-empty ISO 8601 timestamp') from error
    if parsed.tzinfo is None:
        raise ValueError(f'{name} must include a timezone')


def validate_model_bundle(bundle, require_training_summary=False):
    if not isinstance(bundle, dict):
        raise ValueError('model bundle must be a JSON-like object')
    _validate_timestamp(bundle.get('trained_at'), 'model trained_at')

    for model_name in ('day1', 'day3'):
        model = bundle.get(model_name)
        if not isinstance(model, dict):
            raise ValueError(f'model bundle is missing the {model_name} model')
        if model.get('model') is None or model.get('scaler') is None:
            raise ValueError(f'{model_name} model or scaler is missing')
        features = model.get('features')
        if not isinstance(features, list) or not features:
            raise ValueError(f'{model_name} model features must be a non-empty list')

    training_summary = bundle.get('training_summary')
    if training_summary is None:
        if require_training_summary:
            raise ValueError('trained model bundle is missing training_summary')
        return
    if not isinstance(training_summary, dict):
        raise ValueError('training_summary must be an object')

    for name, minimum in REQUIRED_TRAINING_COUNTS.items():
        count = training_summary.get(name)
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError(f'training_summary.{name} must be an integer')
        if count < minimum:
            raise ValueError(
                f'training_summary.{name} is {count}; expected at least {minimum}'
            )


def _reject_json_constant(value):
    raise ValueError(f'forecast JSON contains non-finite number {value}')


def validate_forecast_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError('forecast payload must be an object')
    _validate_timestamp(payload.get('generated_at_utc'), 'generated_at_utc')

    rows = payload.get('forecasts')
    expected_count = len(EXPECTED_STATIONS) * 3
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError(f'forecasts must contain exactly {expected_count} rows')

    seen = set()
    dates_by_day = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('every forecast row must be an object')

        station = row.get('Station')
        day = row.get('Forecast_Day')
        forecast_date = row.get('Forecast_Date')
        if not isinstance(station, str) or station not in EXPECTED_STATIONS:
            raise ValueError(f'forecast row has unexpected station {station!r}')
        if isinstance(day, bool) or not isinstance(day, int) or day not in (1, 2, 3):
            raise ValueError(f'forecast row has invalid Forecast_Day {day!r}')
        try:
            parsed_date = date.fromisoformat(forecast_date)
        except (TypeError, ValueError) as error:
            raise ValueError('Forecast_Date must be an ISO 8601 date') from error

        key = (day, station)
        if key in seen:
            raise ValueError(f'duplicate forecast row for day {day}, station {station}')
        seen.add(key)
        dates_by_day.setdefault(day, set()).add(parsed_date)

        required_fields = [
            f'{prefix}_{percentile}_KT'
            for prefix in ('Raw', 'AI_Adjusted')
            for percentile in PERCENTILES
        ]
        if day in (1, 2):
            required_fields.extend(('Raw_Det_Gust_KT', 'AI_Adjusted_Det_Gust_KT'))
        for field in required_fields:
            value = row.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f'day {day} station {station} needs a finite, non-negative {field}'
                )
        adjusted_percentiles = [
            row[f'AI_Adjusted_{percentile}_KT'] for percentile in PERCENTILES
        ]
        if any(
            lower > upper
            for lower, upper in zip(adjusted_percentiles, adjusted_percentiles[1:])
        ):
            raise ValueError(
                f'day {day} station {station} AI-adjusted percentiles must be nondecreasing'
            )

    expected = {
        (day, station)
        for day in (1, 2, 3)
        for station in EXPECTED_STATIONS
    }
    if seen != expected:
        missing = sorted(expected - seen)
        raise ValueError(f'forecast payload is missing station/day rows: {missing}')

    for day in (1, 2, 3):
        day_dates = dates_by_day.get(day, set())
        if len(day_dates) != 1:
            raise ValueError(f'Forecast_Date must be consistent for day {day}')
    first_day = next(iter(dates_by_day[1]))
    for day in (2, 3):
        expected_date = first_day + timedelta(days=day - 1)
        if dates_by_day[day] != {expected_date}:
            raise ValueError(f'Forecast_Date for day {day} must be {expected_date}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-bundle', required=True, type=Path)
    parser.add_argument('--forecast-json', required=True, type=Path)
    parser.add_argument('--require-training-summary', action='store_true')
    args = parser.parse_args(argv)

    try:
        model_bundle = joblib.load(args.model_bundle)
        with args.forecast_json.open(encoding='utf-8') as input_file:
            payload = json.load(input_file, parse_constant=_reject_json_constant)
        validate_model_bundle(
            model_bundle,
            require_training_summary=args.require_training_summary,
        )
        validate_forecast_payload(payload)
    except (OSError, ValueError) as error:
        parser.error(f'validation failed: {error}')

    print(
        f"Validation passed: trained model bundle and "
        f"{len(payload['forecasts'])} complete forecast rows."
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

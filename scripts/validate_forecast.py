"""Validate trained model bundles and structured forecast output."""

import argparse
import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib


EXPECTED_STATIONS = frozenset({'BTV', 'RUT', 'MPV', 'SLK', 'MSS', 'PBG'})
PERCENTILES = ('10th', '25th', 'Median', '75th', '90th')
VERIFICATION_PERCENTILE_BANDS = (
    'At/below 10th',
    '10th-25th',
    '25th-median',
    'Median-75th',
    '75th-90th',
    'Above 90th',
)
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

    rrfs_model = bundle.get('day3_rrfs')
    if rrfs_model is not None:
        if not isinstance(rrfs_model, dict):
            raise ValueError('day3_rrfs model must be an object')
        if rrfs_model.get('model') is None or rrfs_model.get('scaler') is None:
            raise ValueError('day3_rrfs model or scaler is missing')
        rrfs_features = rrfs_model.get('features')
        if (
            not isinstance(rrfs_features, list)
            or 'RRFS_Peak_Gust_KT' not in rrfs_features
        ):
            raise ValueError('day3_rrfs model must include the RRFS peak gust feature')
        validation = rrfs_model.get('validation')
        if not isinstance(validation, dict):
            raise ValueError('day3_rrfs model is missing validation results')
        baseline_score = validation.get('nbm_only_pinball')
        rrfs_score = validation.get('rrfs_pinball')
        if (
            isinstance(baseline_score, bool)
            or not isinstance(baseline_score, (int, float))
            or not math.isfinite(baseline_score)
            or isinstance(rrfs_score, bool)
            or not isinstance(rrfs_score, (int, float))
            or not math.isfinite(rrfs_score)
            or rrfs_score >= baseline_score
        ):
            raise ValueError(
                'day3_rrfs validation must show improved held-out pinball score'
            )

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
    rrfs_count = training_summary.get('day3_rrfs_samples')
    if rrfs_count is not None and (
        isinstance(rrfs_count, bool)
        or not isinstance(rrfs_count, int)
        or rrfs_count < 0
    ):
        raise ValueError('training_summary.day3_rrfs_samples must be a non-negative integer')


def _reject_json_constant(value):
    raise ValueError(f'forecast JSON contains non-finite number {value}')


def classify_observed_percentile_band(observed, percentiles):
    if observed <= percentiles[0]:
        return VERIFICATION_PERCENTILE_BANDS[0]
    if observed <= percentiles[1]:
        return VERIFICATION_PERCENTILE_BANDS[1]
    if observed <= percentiles[2]:
        return VERIFICATION_PERCENTILE_BANDS[2]
    if observed <= percentiles[3]:
        return VERIFICATION_PERCENTILE_BANDS[3]
    if observed <= percentiles[4]:
        return VERIFICATION_PERCENTILE_BANDS[4]
    return VERIFICATION_PERCENTILE_BANDS[5]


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
        required_fields.extend(('Raw_Det_Gust_KT', 'AI_Adjusted_Det_Gust_KT'))
        if 'RRFS_Peak_Gust_KT' in row:
            required_fields.append('RRFS_Peak_Gust_KT')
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


def validate_forecast_verification_archive(archive):
    if not isinstance(archive, dict):
        raise ValueError('forecast verification archive must be an object')
    version = archive.get('archive_version')
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError('forecast verification archive has unsupported archive_version')

    forecasts = archive.get('forecasts')
    if not isinstance(forecasts, list):
        raise ValueError('forecast verification archive forecasts must be a list')

    seen = set()
    for row in forecasts:
        if not isinstance(row, dict):
            raise ValueError('every archived forecast must be an object')

        station = row.get('Station')
        day = row.get('Forecast_Day')
        forecast_date = row.get('Forecast_Date')
        if not isinstance(station, str) or station not in EXPECTED_STATIONS:
            raise ValueError(f'archived forecast has unexpected station {station!r}')
        if isinstance(day, bool) or not isinstance(day, int) or day not in (1, 2, 3):
            raise ValueError(f'archived forecast has invalid Forecast_Day {day!r}')
        try:
            date.fromisoformat(forecast_date)
        except (TypeError, ValueError) as error:
            raise ValueError('archived Forecast_Date must be an ISO 8601 date') from error

        issued_at = row.get('Forecast_Issued_At_UTC')
        _validate_timestamp(issued_at, 'Forecast_Issued_At_UTC')
        key = (issued_at, forecast_date, day, station)
        if key in seen:
            raise ValueError(f'duplicate archived forecast for {key!r}')
        seen.add(key)

        adjusted_percentiles = []
        for percentile in PERCENTILES:
            field = f'AI_Adjusted_{percentile}_KT'
            value = row.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f'archived forecast needs a finite, non-negative {field}'
                )
            adjusted_percentiles.append(value)
        if any(
            lower > upper
            for lower, upper in zip(adjusted_percentiles, adjusted_percentiles[1:])
        ):
            raise ValueError(
                'archived AI-adjusted percentiles must be nondecreasing'
            )
        raw_fields = [f'Raw_{percentile}_KT' for percentile in PERCENTILES]
        raw_field_presence = [field in row for field in raw_fields]
        if any(raw_field_presence) and not all(raw_field_presence):
            raise ValueError(
                'archived raw NBM percentiles must be present as a complete set'
            )
        if all(raw_field_presence):
            raw_percentiles = []
            for field in raw_fields:
                value = row[field]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f'archived forecast needs a finite, non-negative {field}'
                    )
                raw_percentiles.append(value)
            if any(
                lower > upper
                for lower, upper in zip(raw_percentiles, raw_percentiles[1:])
            ):
                raise ValueError('archived raw NBM percentiles must be nondecreasing')

        checked_at = row.get('Observation_Checked_At_UTC')
        if checked_at is not None:
            _validate_timestamp(checked_at, 'Observation_Checked_At_UTC')

        observed = row.get('Observed_Peak_Gust_KT')
        band = row.get('AI_Percentile_Band')
        verified_at = row.get('Verified_At_UTC')
        if observed is None:
            if band is not None or verified_at is not None:
                raise ValueError(
                    'unverified archived forecasts cannot have a percentile band or Verified_At_UTC'
                )
        else:
            if (
                isinstance(observed, bool)
                or not isinstance(observed, (int, float))
                or not math.isfinite(observed)
                or observed < 0
            ):
                raise ValueError(
                    'Observed_Peak_Gust_KT must be finite and non-negative'
                )
            if band not in VERIFICATION_PERCENTILE_BANDS:
                raise ValueError('verified forecasts need a valid AI_Percentile_Band')
            if band != classify_observed_percentile_band(
                observed,
                adjusted_percentiles,
            ):
                raise ValueError(
                    'AI_Percentile_Band does not match the observed gust and percentiles'
                )
            _validate_timestamp(verified_at, 'Verified_At_UTC')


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

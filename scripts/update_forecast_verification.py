"""Archive recent forecasts and attach observed gusts when available."""

import argparse
import concurrent.futures
import json
import logging
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

if __package__:
    from .validate_forecast import (
        PERCENTILES,
        classify_observed_percentile_band,
        validate_forecast_payload,
        validate_forecast_verification_archive,
    )
else:
    from validate_forecast import (
        PERCENTILES,
        classify_observed_percentile_band,
        validate_forecast_payload,
        validate_forecast_verification_archive,
    )


RETENTION_DAYS = 30
_SPEED_RE = re.compile(r'HIGHEST\s+WIND\s+SPEED\s+(\d+|MM)', re.IGNORECASE)
_GUST_RE = re.compile(r'HIGHEST\s+GUST\s+SPEED\s+(\d+|MM)', re.IGNORECASE)
_LOGGER = logging.getLogger(__name__)


def fetch_observed_peak_gust(forecast_date, station):
    target_date = date.fromisoformat(forecast_date)
    query_date = (target_date + timedelta(days=1)).isoformat()
    response = requests.get(
        'https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json',
        params={
            'cccc': 'KBTV',
            'pil': f'CLI{station}',
            'date': query_date,
        },
        timeout=15,
    )
    response.raise_for_status()
    records = response.json().get('data', [])
    if not isinstance(records, list):
        raise ValueError('IEM climate report response data must be a list')

    date_headers = (
        target_date.strftime('%B %d %Y').upper().replace(' 0', ' '),
        target_date.strftime('%m/%d/%Y'),
    )
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('IEM climate report records must be objects')
        text_link = record.get('text_link')
        if not text_link:
            continue
        bulletin_response = requests.get(text_link, timeout=15)
        bulletin_response.raise_for_status()
        bulletin = bulletin_response.text
        if not any(header in bulletin.upper() for header in date_headers):
            continue

        speed_match = _SPEED_RE.search(bulletin)
        gust_match = _GUST_RE.search(bulletin)
        speed_mph = (
            int(speed_match.group(1))
            if speed_match and speed_match.group(1).isdigit()
            else None
        )
        if gust_match:
            gust_mph = (
                int(gust_match.group(1))
                if gust_match.group(1).isdigit()
                else speed_mph
            )
        else:
            gust_mph = speed_mph
        if gust_mph is not None:
            return round(gust_mph / 1.15078, 2)
        return None
    return None


def _archive_row(forecast, issued_at):
    row = {
        'Forecast_Issued_At_UTC': issued_at,
        'Forecast_Date': forecast['Forecast_Date'],
        'Forecast_Day': forecast['Forecast_Day'],
        'Station': forecast['Station'],
        'Observed_Peak_Gust_KT': None,
        'AI_Percentile_Band': None,
        'Observation_Checked_At_UTC': None,
        'Verified_At_UTC': None,
    }
    for percentile in PERCENTILES:
        raw_field = f'Raw_{percentile}_KT'
        field = f'AI_Adjusted_{percentile}_KT'
        row[raw_field] = forecast[raw_field]
        row[field] = forecast[field]
    return row


def update_verification_archive(
    payload,
    archive,
    *,
    now=None,
    observation_fetcher=fetch_observed_peak_gust,
):
    validate_forecast_payload(payload)
    if archive is None:
        archive = {'archive_version': 1, 'forecasts': []}
    validate_forecast_verification_archive(archive)

    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('verification update time must include a timezone')
    run_date = now.astimezone(timezone.utc).date()
    retention_start = run_date - timedelta(days=RETENTION_DAYS - 1)

    archived_rows = list(archive['forecasts'])
    known = {
        (
            row['Forecast_Issued_At_UTC'],
            row['Forecast_Date'],
            row['Forecast_Day'],
            row['Station'],
        )
        for row in archived_rows
    }
    for forecast in payload['forecasts']:
        key = (
            payload['generated_at_utc'],
            forecast['Forecast_Date'],
            forecast['Forecast_Day'],
            forecast['Station'],
        )
        if key not in known:
            archived_rows.append(_archive_row(forecast, payload['generated_at_utc']))
            known.add(key)

    archived_rows = [
        row for row in archived_rows
        if date.fromisoformat(row['Forecast_Date']) >= retention_start
    ]

    pending_keys = {}
    for row in archived_rows:
        forecast_date = date.fromisoformat(row['Forecast_Date'])
        if (
            row['Observed_Peak_Gust_KT'] is not None
            or forecast_date >= run_date
            or forecast_date < retention_start
        ):
            continue
        checked_at = row['Observation_Checked_At_UTC']
        if checked_at is not None:
            checked_date = datetime.fromisoformat(
                checked_at.replace('Z', '+00:00')
            ).astimezone(timezone.utc).date()
            if checked_date >= run_date:
                continue
        pending_keys[(row['Forecast_Date'], row['Station'])] = None

    observations = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(observation_fetcher, forecast_date, station): (
                forecast_date,
                station,
            )
            for forecast_date, station in pending_keys
        }
        for future, key in futures.items():
            try:
                observations[key] = future.result()
            except requests.RequestException as error:
                _LOGGER.warning(
                    'Could not retrieve IEM observation for %s %s: %s',
                    key[0],
                    key[1],
                    error,
                )
                observations[key] = None

    checked_at = now.astimezone(timezone.utc).isoformat()
    for row in archived_rows:
        key = (row['Forecast_Date'], row['Station'])
        if key not in observations:
            continue
        observed = observations[key]
        row['Observation_Checked_At_UTC'] = checked_at
        if observed is not None:
            if (
                isinstance(observed, bool)
                or not isinstance(observed, (int, float))
                or not math.isfinite(observed)
                or observed < 0
            ):
                raise ValueError(
                    'observed peak gust must be finite and non-negative'
                )
            percentiles = [
                row[f'AI_Adjusted_{percentile}_KT']
                for percentile in PERCENTILES
            ]
            row['Observed_Peak_Gust_KT'] = observed
            row['AI_Percentile_Band'] = classify_observed_percentile_band(
                observed,
                percentiles,
            )
            row['Verified_At_UTC'] = checked_at

    updated_archive = {
        'archive_version': 1,
        'forecasts': sorted(
            archived_rows,
            key=lambda row: (
                row['Forecast_Date'],
                row['Forecast_Issued_At_UTC'],
                row['Forecast_Day'],
                row['Station'],
            ),
        ),
    }
    validate_forecast_verification_archive(updated_archive)
    return updated_archive


def _reject_json_constant(value):
    raise ValueError(f'JSON contains non-finite number {value}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast-json', required=True, type=Path)
    parser.add_argument('--archive-json', required=True, type=Path)
    args = parser.parse_args(argv)

    if args.forecast_json.resolve() == args.archive_json.resolve():
        parser.error('--forecast-json and --archive-json must be different files')

    try:
        with args.forecast_json.open(encoding='utf-8') as input_file:
            payload = json.load(input_file, parse_constant=_reject_json_constant)
        if args.archive_json.exists():
            with args.archive_json.open(encoding='utf-8') as archive_file:
                archive = json.load(
                    archive_file,
                    parse_constant=_reject_json_constant,
                )
        else:
            archive = None
        updated_archive = update_verification_archive(payload, archive)
        args.archive_json.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = args.archive_json.with_name(
            f'{args.archive_json.name}.tmp'
        )
        with temporary_path.open('w', encoding='utf-8') as output_file:
            json.dump(updated_archive, output_file, indent=2, allow_nan=False)
            output_file.write('\n')
        temporary_path.replace(args.archive_json)
    except (OSError, ValueError, requests.RequestException) as error:
        parser.error(f'verification update failed: {error}')

    verified = sum(
        row['Observed_Peak_Gust_KT'] is not None
        for row in updated_archive['forecasts']
    )
    print(
        f"Updated 30-day forecast verification archive: {verified} verified, "
        f"{len(updated_archive['forecasts']) - verified} awaiting observations."
    )
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')
    raise SystemExit(main())

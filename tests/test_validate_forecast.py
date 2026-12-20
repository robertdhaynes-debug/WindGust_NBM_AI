import csv
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from scripts.forecast_postprocessing import (
    apply_qdm_calibration,
    fit_qdm_calibration,
    project_non_decreasing,
)
from scripts.day3_rrfs_model import fit_validated_day3_rrfs_model
from scripts.nbm_forecast import parse_nbm_deterministic, parse_nbm_forecast
from scripts.render_forecast_report import render_forecast_report
from scripts.update_forecast_verification import (
    fetch_observed_peak_gust,
    update_verification_archive,
)
from scripts.validate_forecast import (
    EXPECTED_STATIONS,
    PERCENTILES,
    classify_observed_percentile_band,
    validate_forecast_payload,
    validate_forecast_verification_archive,
    validate_model_bundle,
)


def make_forecast_payload():
    first_date = date(2026, 12, 12)
    rows = []
    for day in (1, 2, 3):
        forecast_date = (first_date + timedelta(days=day - 1)).isoformat()
        for station in EXPECTED_STATIONS:
            row = {
                'Station': station,
                'Forecast_Date': forecast_date,
                'Forecast_Day': day,
            }
            for prefix in ('Raw', 'AI_Adjusted'):
                for percentile in PERCENTILES:
                    row[f'{prefix}_{percentile}_KT'] = 10.0
            row['Raw_Det_Gust_KT'] = 10.0
            row['AI_Adjusted_Det_Gust_KT'] = 10.0
            if day == 3:
                row['RRFS_Peak_Gust_KT'] = 12.0
                row['RRFS_Peak_Forecast_Hour'] = 'F53'
            rows.append(row)
    return {
        'generated_at_utc': '2026-12-12T12:00:00+00:00',
        'forecasts': rows,
    }


def make_model_bundle():
    return {
        'trained_at': '2026-12-12T12:00:00+00:00',
        'day1': {'model': object(), 'scaler': object(), 'features': ['feature']},
        'day3': {'model': object(), 'scaler': object(), 'features': ['feature']},
        'training_summary': {
            'nbm_records': 500,
            'observation_records': 700,
            'hrrr_records': 750,
            'day1_2_samples': 400,
            'day3_nbm_records': 500,
            'day3_samples': 400,
            'day3_rrfs_samples': 0,
        },
    }


class ValidateModelBundleTests(unittest.TestCase):
    def test_accepts_complete_training_bundle(self):
        validate_model_bundle(make_model_bundle(), require_training_summary=True)

    def test_rejects_insufficient_training_samples(self):
        bundle = make_model_bundle()
        bundle['training_summary']['day1_2_samples'] = 10

        with self.assertRaisesRegex(ValueError, 'day1_2_samples'):
            validate_model_bundle(bundle, require_training_summary=True)

    def test_accepts_legacy_bundle_without_summary_for_daily_forecasts(self):
        bundle = make_model_bundle()
        del bundle['training_summary']

        validate_model_bundle(bundle)

    def test_requires_day_three_rrfs_model_to_pass_holdout_validation(self):
        bundle = make_model_bundle()
        bundle['day3_rrfs'] = {
            'model': object(),
            'scaler': object(),
            'features': ['RRFS_Peak_Gust_KT'],
            'validation': {
                'nbm_only_pinball': 1.0,
                'rrfs_pinball': 1.0,
            },
        }

        with self.assertRaisesRegex(ValueError, 'improved held-out pinball score'):
            validate_model_bundle(bundle)

    def test_requires_summary_after_training(self):
        bundle = make_model_bundle()
        del bundle['training_summary']

        with self.assertRaisesRegex(ValueError, 'missing training_summary'):
            validate_model_bundle(bundle, require_training_summary=True)


class ValidateForecastPayloadTests(unittest.TestCase):
    def test_accepts_complete_three_day_forecast(self):
        validate_forecast_payload(make_forecast_payload())

    def test_rejects_missing_station_day_row(self):
        payload = make_forecast_payload()
        payload['forecasts'].pop()

        with self.assertRaisesRegex(ValueError, 'exactly 18 rows'):
            validate_forecast_payload(payload)

    def test_rejects_non_finite_forecast_value(self):
        payload = make_forecast_payload()
        payload['forecasts'][0]['AI_Adjusted_Median_KT'] = float('nan')

        with self.assertRaisesRegex(ValueError, 'finite, non-negative'):
            validate_forecast_payload(payload)

    def test_requires_day_three_deterministic_values(self):
        payload = make_forecast_payload()
        row = next(row for row in payload['forecasts'] if row['Forecast_Day'] == 3)
        del row['Raw_Det_Gust_KT']

        with self.assertRaisesRegex(ValueError, 'Raw_Det_Gust_KT'):
            validate_forecast_payload(payload)

    def test_rejects_non_consecutive_forecast_dates(self):
        payload = make_forecast_payload()
        payload['forecasts'][-1]['Forecast_Date'] = '2026-12-15'

        with self.assertRaisesRegex(ValueError, 'consistent for day 3'):
            validate_forecast_payload(payload)

    def test_rejects_crossed_ai_adjusted_percentiles(self):
        payload = make_forecast_payload()
        row = payload['forecasts'][0]
        row['AI_Adjusted_75th_KT'] = 9.0
        row['AI_Adjusted_90th_KT'] = 8.0

        with self.assertRaisesRegex(ValueError, 'must be nondecreasing'):
            validate_forecast_payload(payload)


class ForecastVerificationTests(unittest.TestCase):
    @patch('scripts.update_forecast_verification.requests.get')
    def test_reads_matching_iem_daily_climate_report(self, get):
        list_response = Mock()
        list_response.json.return_value = {
            'data': [{'text_link': 'https://example.test/climate-report'}],
        }
        bulletin_response = Mock()
        bulletin_response.text = (
            'CLIMATE REPORT\nDECEMBER 12 2026\n'
            'HIGHEST GUST SPEED 40'
        )
        get.side_effect = [list_response, bulletin_response]

        observed = fetch_observed_peak_gust('2026-12-12', 'BTV')

        self.assertEqual(34.76, observed)
        self.assertEqual(2, get.call_count)
        self.assertEqual(
            'https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json',
            get.call_args_list[0].args[0],
        )
        self.assertEqual(
            {'cccc': 'KBTV', 'pil': 'CLIBTV', 'date': '2026-12-13'},
            get.call_args_list[0].kwargs['params'],
        )

    def test_classifies_observation_at_each_ai_percentile_boundary(self):
        percentiles = [5.0, 10.0, 15.0, 20.0, 25.0]
        self.assertEqual(
            'At/below 10th',
            classify_observed_percentile_band(5.0, percentiles),
        )
        self.assertEqual(
            '10th-25th',
            classify_observed_percentile_band(10.0, percentiles),
        )
        self.assertEqual(
            '25th-median',
            classify_observed_percentile_band(15.0, percentiles),
        )
        self.assertEqual(
            'Median-75th',
            classify_observed_percentile_band(20.0, percentiles),
        )
        self.assertEqual(
            '75th-90th',
            classify_observed_percentile_band(25.0, percentiles),
        )
        self.assertEqual(
            'Above 90th',
            classify_observed_percentile_band(26.0, percentiles),
        )

    def test_archives_forecasts_and_verifies_elapsed_dates(self):
        payload = make_forecast_payload()
        for row in payload['forecasts']:
            for percentile, value in zip(PERCENTILES, (5, 7, 10, 12, 15)):
                row[f'AI_Adjusted_{percentile}_KT'] = float(value)

        calls = []

        def fetch_observation(forecast_date, station):
            calls.append((forecast_date, station))
            return 13.0

        now = datetime(2026, 12, 13, 12, tzinfo=timezone.utc)
        archive = update_verification_archive(
            payload,
            None,
            now=now,
            observation_fetcher=fetch_observation,
        )

        self.assertEqual(18, len(archive['forecasts']))
        self.assertEqual(len(EXPECTED_STATIONS), len(calls))
        verified = [
            row for row in archive['forecasts']
            if row['Forecast_Date'] == '2026-12-12'
        ]
        self.assertEqual(len(EXPECTED_STATIONS), len(verified))
        self.assertTrue(
            all(row['AI_Percentile_Band'] == '75th-90th' for row in verified)
        )
        self.assertTrue(
            all(row['Observed_Peak_Gust_KT'] == 13.0 for row in verified)
        )
        self.assertTrue(all(row['Raw_Median_KT'] == 10.0 for row in verified))
        validate_forecast_verification_archive(archive)

        legacy_archive = json.loads(json.dumps(archive))
        for row in legacy_archive['forecasts']:
            for percentile in PERCENTILES:
                row.pop(f'Raw_{percentile}_KT')
        validate_forecast_verification_archive(legacy_archive)

        invalid_archive = json.loads(json.dumps(archive))
        invalid_archive['forecasts'][0]['AI_Percentile_Band'] = 'At/below 10th'
        with self.assertRaisesRegex(ValueError, 'does not match'):
            validate_forecast_verification_archive(invalid_archive)

        repeated_archive = update_verification_archive(
            payload,
            archive,
            now=now,
            observation_fetcher=fetch_observation,
        )
        self.assertEqual(18, len(repeated_archive['forecasts']))
        self.assertEqual(len(EXPECTED_STATIONS), len(calls))

    def test_discards_forecasts_older_than_the_rolling_retention_window(self):
        old_payload = make_forecast_payload()
        old_payload['generated_at_utc'] = '2026-11-13T12:00:00+00:00'
        for row in old_payload['forecasts']:
            forecast_day = row['Forecast_Day']
            row['Forecast_Date'] = (
                date(2026, 11, 13) + timedelta(days=forecast_day - 1)
            ).isoformat()
        old_archive = update_verification_archive(
            old_payload,
            None,
            now=datetime(2026, 11, 13, 12, tzinfo=timezone.utc),
            observation_fetcher=lambda _forecast_date, _station: None,
        )

        updated_archive = update_verification_archive(
            make_forecast_payload(),
            old_archive,
            now=datetime(2026, 12, 13, 12, tzinfo=timezone.utc),
            observation_fetcher=lambda _forecast_date, _station: None,
        )

        archived_dates = {
            row['Forecast_Date'] for row in updated_archive['forecasts']
        }
        self.assertNotIn('2026-11-13', archived_dates)
        self.assertIn('2026-11-14', archived_dates)

    def test_report_renders_verified_outcomes_and_downloadable_archive(self):
        payload = make_forecast_payload()
        payload['generated_at_utc'] = '2026-12-09T12:00:00+00:00'
        verified_forecast = next(
            row for row in payload['forecasts']
            if row['Station'] == 'BTV' and row['Forecast_Day'] == 1
        )
        for percentile, value in zip(
            PERCENTILES,
            (20.4, 21.4, 22.4, 23.4, 24.4),
        ):
            verified_forecast[f'AI_Adjusted_{percentile}_KT'] = value
        for percentile, value in zip(
            PERCENTILES,
            (19.4, 20.4, 21.4, 22.4, 23.4),
        ):
            verified_forecast[f'Raw_{percentile}_KT'] = value
        for row in payload['forecasts']:
            forecast_day = row['Forecast_Day']
            row['Forecast_Date'] = (
                date(2026, 12, 10) + timedelta(days=forecast_day - 1)
            ).isoformat()
        now = datetime(2026, 12, 13, 12, tzinfo=timezone.utc)
        archive = update_verification_archive(
            payload,
            None,
            now=now,
            observation_fetcher=lambda forecast_date, station: (
                21.7
                if forecast_date == '2026-12-10' and station == 'BTV'
                else 10.0
            ),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            render_forecast_report(payload, output_dir, archive)

            report = (output_dir / 'index.html').read_text(encoding='utf-8')
            self.assertIn('Day 1 Verification', report)
            self.assertIn('Day 2 Verification', report)
            self.assertIn('Day 3 Verification', report)
            self.assertIn('verification.json', report)
            self.assertIn('AI-adjusted (ML)', report)
            self.assertIn('Raw NBM', report)
            self.assertIn('22.4 kt', report)
            self.assertIn('+0.7 kt', report)
            self.assertIn('-0.3 kt', report)
            self.assertEqual(18, report.count('class="mini-chart verification-chart"'))
            self.assertEqual(18, report.count('class="observed-marker"'))
            for day in (1, 2, 3):
                self.assertIn(f'Day {day} verification</h2>', report)
            self.assertTrue((output_dir / 'verification.json').is_file())
            self.assertEqual(
                archive,
                json.loads(
                    (output_dir / 'verification.json').read_text(encoding='utf-8')
                ),
            )


class QdmCalibrationTests(unittest.TestCase):
    def test_projection_pools_only_crossed_values(self):
        self.assertEqual(
            [10.0, 25.0, 25.0, 45.0],
            project_non_decreasing([10.0, 30.0, 20.0, 45.0]),
        )

    def test_missing_calibration_retains_minimum_raw_spread(self):
        self.assertEqual(
            [23.0, 26.5, 30.0, 33.5, 37.0],
            apply_qdm_calibration(
                [30.0, 30.0, 30.0, 30.0, 30.0],
                [10.0, 20.0, 30.0, 40.0, 50.0],
                'BTV',
                None,
            ),
        )

    def test_increases_raw_spread_share_when_needed_to_avoid_crossing(self):
        calibrated = apply_qdm_calibration(
            [30.0, 30.0, 30.0, 5.0, 30.0],
            [10.0, 20.0, 30.0, 40.0, 50.0],
            'BTV',
            None,
        )

        self.assertEqual(sorted(calibrated), calibrated)
        self.assertEqual(30.0, calibrated[2])
        self.assertAlmostEqual(calibrated[2], calibrated[3])

    def test_fits_from_expanding_window_predictions_and_applies_damping(self):
        rows = []
        stations = {'BTV': 0.0, 'RUT': 1.0, 'MPV': -1.0, 'SLK': 0.5}
        for day in range(40):
            date_value = (date(2026, 1, 1) + timedelta(days=day)).isoformat()
            for station, station_offset in stations.items():
                median = 15.0 + day * 0.4 + station_offset
                raw = [median - 8, median - 4, median, median + 4, median + 8]
                observed = median + 3.0 + ((day % 5) - 2) * 0.3 + station_offset * 0.2
                row = {
                    'Date': date_value,
                    'Station': station,
                    'feature': median,
                    'Observed_Peak_Gust_KT': observed,
                }
                for index, percentile in enumerate(PERCENTILES):
                    row[percentile] = raw[index]
                    row[f'Bias_{percentile}'] = observed - raw[index]
                rows.append(row)

        calibration = fit_qdm_calibration(
            pd.DataFrame(rows),
            ['feature'],
            [f'Bias_{percentile}' for percentile in PERCENTILES],
            list(PERCENTILES),
        )

        self.assertIsNotNone(calibration['pooled'])
        self.assertIn('BTV', calibration['by_station'])
        self.assertLess(calibration['oof_samples'], len(rows))
        self.assertGreaterEqual(calibration['weight'], 0.0)
        self.assertLessEqual(calibration['weight'], 1.0)
        calibrated = apply_qdm_calibration(
            [14.0, 23.0, 32.0, 35.0, 45.0],
            [10.0, 20.0, 30.0, 40.0, 50.0],
            'BTV',
            calibration,
        )
        self.assertEqual(sorted(calibrated), calibrated)

    def test_median_only_scenario_uses_high_wind_calibration(self):
        rows = []
        stations = ('BTV', 'RUT', 'MPV', 'SLK')
        for day in range(40):
            date_value = (date(2026, 1, 1) + timedelta(days=day)).isoformat()
            for station in stations:
                median = 36.0
                raw = [18.0, 22.0, median, 42.0, 46.0]
                observed = 38.0
                row = {
                    'Date': date_value,
                    'Station': station,
                    'feature': median,
                    'Deterministic_NBM_Gust': 20.0,
                    'Median (G24P5)': median,
                    'Observed_Peak_Gust_KT': observed,
                }
                for index, percentile in enumerate(PERCENTILES):
                    row[percentile] = raw[index]
                    row[f'Bias_{percentile}'] = observed - raw[index]
                rows.append(row)

        calibration = fit_qdm_calibration(
            pd.DataFrame(rows),
            ['feature'],
            [f'Bias_{percentile}' for percentile in PERCENTILES],
            list(PERCENTILES),
            deterministic_column='Deterministic_NBM_Gust',
            median_column='Median (G24P5)',
            high_wind_threshold=25.0,
            high_wind_median_threshold=35.0,
            high_wind_sample_weight=2.0,
        )

        self.assertIsNotNone(calibration['pooled'])
        self.assertGreater(calibration['oof_samples'], 0)


class Day3RRFSModelTests(unittest.TestCase):
    def make_training_frame(self, days=50):
        rows = []
        station_offsets = dict(zip(EXPECTED_STATIONS, range(len(EXPECTED_STATIONS))))
        for day in range(days):
            date_value = (date(2026, 8, 17) + timedelta(days=day)).isoformat()
            signal = ((day % 9) - 4) * 0.8
            for station, offset in station_offsets.items():
                raw_quantiles = [
                    10.0 + offset,
                    15.0 + offset,
                    20.0 + offset,
                    25.0 + offset,
                    30.0 + offset,
                ]
                observed = raw_quantiles[2] + signal
                row = {
                    'Date': date_value,
                    'Station': station,
                    'Observed_Peak_Gust_KT': observed,
                    'NBM_Spread_90_10': 20.0,
                    'Deterministic_NBM_Gust': raw_quantiles[2],
                    'RRFS_Peak_Gust_KT': raw_quantiles[2] + signal,
                }
                for percentile, value in zip(PERCENTILES, raw_quantiles):
                    row[percentile] = value
                    row[f'Bias_{percentile}'] = observed - value
                rows.append(row)
        return pd.DataFrame(rows)

    def test_uses_rrfs_only_when_chronological_holdout_improves(self):
        frame = self.make_training_frame()

        model_bundle, validation = fit_validated_day3_rrfs_model(
            frame,
            frame,
            [
                *PERCENTILES,
                'NBM_Spread_90_10',
                'Deterministic_NBM_Gust',
            ],
            [f'Bias_{percentile}' for percentile in PERCENTILES],
            list(PERCENTILES),
        )

        self.assertIsNotNone(model_bundle)
        self.assertLess(
            validation['rrfs_pinball'],
            validation['nbm_only_pinball'],
        )
        self.assertEqual(6, model_bundle['model'].coef_.shape[0])
        self.assertEqual('RRFS_Peak_Gust_KT', model_bundle['features'][-1])
        saved_bundle = make_model_bundle()
        saved_bundle['day3_rrfs'] = model_bundle
        validate_model_bundle(saved_bundle)

    def test_disables_rrfs_model_when_too_few_dates_for_holdout(self):
        frame = self.make_training_frame(days=12)

        model_bundle, validation = fit_validated_day3_rrfs_model(
            frame,
            frame,
            [
                *PERCENTILES,
                'NBM_Spread_90_10',
                'Deterministic_NBM_Gust',
            ],
            [f'Bias_{percentile}' for percentile in PERCENTILES],
            list(PERCENTILES),
        )

        self.assertIsNone(model_bundle)
        self.assertIn('need at least', validation['reason'])

    def test_keeps_nbm_baseline_when_rrfs_does_not_improve_holdout(self):
        frame = self.make_training_frame()
        frame['RRFS_Peak_Gust_KT'] = 20.0

        model_bundle, validation = fit_validated_day3_rrfs_model(
            frame,
            frame,
            [
                *PERCENTILES,
                'NBM_Spread_90_10',
                'Deterministic_NBM_Gust',
            ],
            [f'Bias_{percentile}' for percentile in PERCENTILES],
            list(PERCENTILES),
        )

        self.assertIsNone(model_bundle)
        self.assertIn('did not improve', validation['reason'])


class NBMParsingTests(unittest.TestCase):
    def test_nbp_percentiles_and_nbe_deterministic_gust_use_matching_lead(self):
        percentile_bulletin = '\n'.join([
            'KBTV NBM NBP GUIDANCE',
            'G24P1 5 6 7',
            'G24P2 8 9 10',
            'G24P5 11 12 13',
            'G24P7 14 15 16',
            'G24P9 17 18 19',
        ])
        deterministic_bulletin = '\n'.join([
            'KBTV NBM NBE GUIDANCE',
            'FHR 23 35|47 59|71 83',
            'GST 4|7 8|10 6|3',
        ])

        rows = parse_nbm_forecast(
            percentile_bulletin,
            date(2026, 12, 16),
            forecast_offset_days=2,
        )
        deterministic = parse_nbm_deterministic(
            deterministic_bulletin,
            forecast_offset_days=2,
        )
        live_deterministic = parse_nbm_deterministic(
            deterministic_bulletin,
            forecast_offset_days=0,
        )

        self.assertEqual(1, len(rows))
        self.assertEqual(13, rows[0]['Median (G24P5)'])
        self.assertEqual({'BTV': 6}, deterministic)
        self.assertEqual({'BTV': 7}, live_deterministic)


class RenderForecastReportTests(unittest.TestCase):
    def test_runs_as_a_script_from_outside_the_repository(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / 'forecast.json'
            output_dir = temp_path / 'site'
            input_path.write_text(json.dumps(make_forecast_payload()), encoding='utf-8')
            script_path = (
                Path(__file__).resolve().parents[1]
                / 'scripts'
                / 'render_forecast_report.py'
            )

            subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    '--forecast-json',
                    str(input_path),
                    '--output-dir',
                    str(output_dir),
                ],
                cwd=temp_path,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertTrue((output_dir / 'index.html').is_file())

    def test_writes_html_csv_and_json_for_valid_forecast(self):
        payload = make_forecast_payload()
        forecast_row = payload['forecasts'][0]
        forecast_row['Extra <field>'] = '<script>alert(1)</script>'
        for percentile, adjusted, raw in zip(
            PERCENTILES,
            (12.0, 14.0, 16.0, 18.0, 20.0),
            (8.0, 9.0, 10.0, 11.0, 12.0),
        ):
            forecast_row[f'AI_Adjusted_{percentile}_KT'] = adjusted
            forecast_row[f'Raw_{percentile}_KT'] = raw

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            render_forecast_report(payload, output_dir)

            report = (output_dir / 'index.html').read_text(encoding='utf-8')
            self.assertIn('href="forecast.csv"', report)
            self.assertIn('id="tab-forecast-day-1"', report)
            self.assertIn('aria-pressed="true"', report)
            self.assertIn('data-panel="forecast-day-3"', report)
            self.assertEqual(18, report.count('class="station-card"'))
            self.assertIn('Deterministic gust', report)
            self.assertIn('Probabilistic gust', report)
            self.assertEqual(18, report.count('aria-label="NBM deterministic gusts in knots"'))
            self.assertNotIn('RRFS F53', report)
            self.assertNotIn('class="deterministic-bar rrfs"', report)
            self.assertEqual(
                18,
                report.count(
                    'aria-label="AI-adjusted (ML) 10th to 90th percentile range and median"'
                ),
            )
            self.assertEqual(
                18,
                report.count(
                    'aria-label="NBM 10th to 90th percentile range and median"'
                ),
            )
            self.assertIn(
                '<div class="percentile-tile ai_adjusted">'
                '<span>10th</span><strong>12.0 kt</strong></div>',
                report,
            )
            self.assertIn(
                '<div class="percentile-tile raw">'
                '<span>10th</span><strong>8.0 kt</strong></div>',
                report,
            )
            self.assertNotIn('Show all forecast values', report)
            self.assertNotIn('class="table-scroll"', report)
            self.assertNotIn('Extra &lt;field&gt;', report)
            self.assertEqual(
                report,
                (output_dir / 'wind_gust_forecast.html').read_text(encoding='utf-8'),
            )
            with (output_dir / 'forecast.csv').open(encoding='utf-8', newline='') as csv_file:
                csv_rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(payload['forecasts']), len(csv_rows))
            self.assertEqual(
                '<script>alert(1)</script>',
                csv_rows[0]['Extra <field>'],
            )
            self.assertEqual(
                payload,
                json.loads((output_dir / 'forecast.json').read_text(encoding='utf-8')),
            )

    def test_rejects_invalid_forecast_before_writing(self):
        payload = make_forecast_payload()
        payload['forecasts'].pop()

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, 'exactly 18 rows'):
                render_forecast_report(payload, temp_dir)
            self.assertEqual([], list(Path(temp_dir).iterdir()))


if __name__ == '__main__':
    unittest.main()

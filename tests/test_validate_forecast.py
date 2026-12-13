import csv
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from scripts.forecast_postprocessing import (
    apply_qdm_calibration,
    fit_qdm_calibration,
    project_non_decreasing,
)
from scripts.render_forecast_report import render_forecast_report
from scripts.validate_forecast import (
    EXPECTED_STATIONS,
    PERCENTILES,
    validate_forecast_payload,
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
            if day in (1, 2):
                row['Raw_Det_Gust_KT'] = 10.0
                row['AI_Adjusted_Det_Gust_KT'] = 10.0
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
        payload['forecasts'][0]['Extra <field>'] = '<script>alert(1)</script>'

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            render_forecast_report(payload, output_dir)

            report = (output_dir / 'index.html').read_text(encoding='utf-8')
            self.assertIn('href="forecast.csv"', report)
            self.assertIn('Extra &lt;field&gt;', report)
            self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', report)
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

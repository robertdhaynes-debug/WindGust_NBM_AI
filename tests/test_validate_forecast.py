import unittest
from datetime import date, timedelta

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


if __name__ == '__main__':
    unittest.main()

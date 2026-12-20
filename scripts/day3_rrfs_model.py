"""Train and validate the Day 3 model that includes RRFS guidance."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

if __package__:
    from .forecast_postprocessing import (
        apply_qdm_calibration,
        fit_qdm_calibration,
        pinball_score,
    )
else:
    from forecast_postprocessing import (
        apply_qdm_calibration,
        fit_qdm_calibration,
        pinball_score,
    )


RRFS_FEATURE = 'RRFS_Peak_Gust_KT'
MIN_TRAIN_DATES = 8
MIN_VALIDATION_DATES = 5


def _fit_model(frame, feature_columns, bias_columns):
    scaler = StandardScaler()
    features = scaler.fit_transform(frame[feature_columns].to_numpy(dtype=float))
    model = Ridge(alpha=15.0)
    model.fit(features, frame[bias_columns].to_numpy(dtype=float))
    return model, scaler


def _forecast_quantiles(frame, biases, raw_quantile_columns, calibration):
    raw = frame[raw_quantile_columns].to_numpy(dtype=float)
    percentile_biases = biases[:, :raw.shape[1]]
    adjusted = np.maximum(
        0.0,
        raw + np.clip(percentile_biases, -12.0, 12.0),
    )
    return np.asarray([
        apply_qdm_calibration(
            forecast,
            raw[index],
            frame.iloc[index]['Station'],
            calibration,
        )
        for index, forecast in enumerate(adjusted)
    ])


def fit_validated_day3_rrfs_model(
    training_frame,
    baseline_frame,
    nbm_features,
    bias_columns,
    raw_quantile_columns,
    deterministic_bias_column=None,
):
    """Return an RRFS model only if a chronological holdout beats NBM alone."""
    if deterministic_bias_column is None:
        deterministic_bias_column = 'Bias_Deterministic_NBM_Gust'

    if (
        deterministic_bias_column not in training_frame.columns
        and 'Deterministic_NBM_Gust' in training_frame.columns
    ):
        training_frame = training_frame.copy()
        training_frame[deterministic_bias_column] = (
            training_frame['Observed_Peak_Gust_KT'].astype(float)
            - training_frame['Deterministic_NBM_Gust'].astype(float)
        )
    if (
        deterministic_bias_column not in baseline_frame.columns
        and 'Deterministic_NBM_Gust' in baseline_frame.columns
    ):
        baseline_frame = baseline_frame.copy()
        baseline_frame[deterministic_bias_column] = (
            baseline_frame['Observed_Peak_Gust_KT'].astype(float)
            - baseline_frame['Deterministic_NBM_Gust'].astype(float)
        )

    feature_columns = [*nbm_features, RRFS_FEATURE]
    required = [
        'Date',
        'Station',
        'Observed_Peak_Gust_KT',
        *feature_columns,
        *bias_columns,
        deterministic_bias_column,
        *raw_quantile_columns,
    ]
    frame = training_frame.dropna(subset=required).copy()
    frame['Date'] = frame['Date'].astype(str)
    dates = sorted(frame['Date'].unique())
    split_index = int(len(dates) * 0.7)
    training_dates = dates[:split_index]
    validation_dates = dates[split_index:]
    if (
        len(training_dates) < MIN_TRAIN_DATES
        or len(validation_dates) < MIN_VALIDATION_DATES
    ):
        return None, {
            'reason': (
                f'need at least {MIN_TRAIN_DATES} training dates and '
                f'{MIN_VALIDATION_DATES} validation dates; got '
                f'{len(training_dates)} and {len(validation_dates)}'
            ),
            'training_dates': len(training_dates),
            'validation_dates': len(validation_dates),
        }

    train = frame[frame['Date'].isin(training_dates)]
    validation = frame[frame['Date'].isin(validation_dates)]
    baseline_required = [
        'Date',
        *nbm_features,
        *bias_columns,
        deterministic_bias_column,
        *raw_quantile_columns,
    ]
    baseline = baseline_frame.copy()
    baseline['Date'] = baseline['Date'].astype(str)
    baseline = baseline.dropna(subset=baseline_required)
    baseline_train = baseline[baseline['Date'] < validation_dates[0]]
    if len(train) <= 10 or len(baseline_train) <= 10:
        return None, {
            'reason': (
                f'only {len(train)} RRFS and {len(baseline_train)} '
                'baseline training samples'
            ),
            'training_dates': len(training_dates),
            'validation_dates': len(validation_dates),
        }

    model_bias_columns = [*bias_columns, deterministic_bias_column]
    baseline_model, baseline_scaler = _fit_model(
        baseline_train,
        nbm_features,
        model_bias_columns,
    )
    baseline_calibration = fit_qdm_calibration(
        baseline_train,
        nbm_features,
        bias_columns,
        raw_quantile_columns,
    )
    rrfs_model, rrfs_scaler = _fit_model(
        train,
        feature_columns,
        model_bias_columns,
    )
    rrfs_calibration = fit_qdm_calibration(
        train,
        feature_columns,
        bias_columns,
        raw_quantile_columns,
    )
    observations = validation['Observed_Peak_Gust_KT'].to_numpy(dtype=float)
    baseline_predictions = baseline_model.predict(
        baseline_scaler.transform(validation[nbm_features].to_numpy(dtype=float))
    )
    rrfs_predictions = rrfs_model.predict(
        rrfs_scaler.transform(validation[feature_columns].to_numpy(dtype=float))
    )
    baseline_score = pinball_score(
        _forecast_quantiles(
            validation,
            baseline_predictions,
            raw_quantile_columns,
            baseline_calibration,
        ),
        observations,
    )
    rrfs_score = pinball_score(
        _forecast_quantiles(
            validation,
            rrfs_predictions,
            raw_quantile_columns,
            rrfs_calibration,
        ),
        observations,
    )
    validation_result = {
        'training_dates': len(training_dates),
        'validation_dates': len(validation_dates),
        'training_samples': len(train),
        'validation_samples': len(validation),
        'nbm_only_pinball': baseline_score,
        'rrfs_pinball': rrfs_score,
    }
    if not rrfs_score < baseline_score:
        validation_result['reason'] = 'RRFS model did not improve held-out pinball score'
        return None, validation_result

    model, scaler = _fit_model(
        frame,
        feature_columns,
        model_bias_columns,
    )
    calibration = fit_qdm_calibration(
        frame,
        feature_columns,
        bias_columns,
        raw_quantile_columns,
    )
    validation_result['reason'] = 'RRFS model improved held-out pinball score'
    return {
        'model': model,
        'scaler': scaler,
        'features': feature_columns,
        'qdm_calibration': calibration,
        'validation': validation_result,
    }, validation_result

"""Fit and apply out-of-sample quantile-delta calibration."""

import math

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


QUANTILE_LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
MIN_REFERENCE_SAMPLES = 30
MIN_OOF_DATES = 8
OOF_SPLITS = 4
QDM_WEIGHTS = np.linspace(0.0, 1.0, 21)


def project_non_decreasing(values):
    """Return the least-squares non-decreasing projection of a short vector."""
    blocks = []
    for value in values:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('quantiles must contain only finite values')
        blocks.append([value, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            right_mean, right_count = blocks.pop()
            left_mean, left_count = blocks.pop()
            count = left_count + right_count
            mean = (left_mean * left_count + right_mean * right_count) / count
            blocks.append([mean, count])

    return [mean for mean, count in blocks for _ in range(count)]


def _build_reference(model_values, observed_values):
    model_values = np.asarray(model_values, dtype=float)
    observed_values = np.asarray(observed_values, dtype=float)
    if len(model_values) < 2 or len(model_values) != len(observed_values):
        return None
    if not np.isfinite(model_values).all() or not np.isfinite(observed_values).all():
        raise ValueError('QDM reference values must be finite')

    sorted_model = np.sort(model_values)
    sorted_observed = np.sort(observed_values)
    ranks = np.linspace(0.0, 1.0, len(sorted_model))
    unique_model, first_indices, counts = np.unique(
        sorted_model,
        return_index=True,
        return_counts=True,
    )
    unique_ranks = np.array([
        ranks[first:first + count].mean()
        for first, count in zip(first_indices, counts)
    ])
    return {
        'model_values': sorted_model.tolist(),
        'observed_values': sorted_observed.tolist(),
        'ranks': ranks.tolist(),
        'unique_model_values': unique_model.tolist(),
        'unique_model_ranks': unique_ranks.tolist(),
    }


def _apply_reference(value, reference):
    model_values = np.asarray(reference['model_values'], dtype=float)
    observed_values = np.asarray(reference['observed_values'], dtype=float)
    ranks = np.asarray(reference['ranks'], dtype=float)
    unique_model_values = np.asarray(reference['unique_model_values'], dtype=float)
    unique_model_ranks = np.asarray(reference['unique_model_ranks'], dtype=float)

    rank = np.interp(float(value), unique_model_values, unique_model_ranks)
    model_quantile = np.interp(rank, ranks, model_values)
    observed_quantile = np.interp(rank, ranks, observed_values)
    return max(0.0, observed_quantile + float(value) - model_quantile)


def _fit_references(predictions, observations, stations, min_station_samples):
    pooled = [
        _build_reference(predictions[:, index], observations)
        for index in range(predictions.shape[1])
    ]
    by_station = {}
    for station in sorted(set(stations)):
        mask = stations == station
        if int(mask.sum()) >= min_station_samples:
            by_station[station] = [
                _build_reference(predictions[mask, index], observations[mask])
                for index in range(predictions.shape[1])
            ]
    return {'pooled': pooled, 'by_station': by_station}


def _map_predictions(predictions, stations, references):
    mapped = np.empty_like(predictions, dtype=float)
    for row_index, station in enumerate(stations):
        station_references = references['by_station'].get(
            station,
            references['pooled'],
        )
        for quantile_index, reference in enumerate(station_references):
            mapped[row_index, quantile_index] = _apply_reference(
                predictions[row_index, quantile_index],
                reference,
            )
    return mapped


def _project_rows(values):
    return np.asarray(
        [project_non_decreasing(row) for row in values],
        dtype=float,
    )


def _pinball_score(predictions, observations):
    errors = observations[:, np.newaxis] - predictions
    losses = np.maximum(
        QUANTILE_LEVELS * errors,
        (QUANTILE_LEVELS - 1.0) * errors,
    )
    return float(losses.mean())


def _disabled_calibration(reason, oof_samples=0):
    return {
        'version': 1,
        'weight': 0.0,
        'pooled': None,
        'by_station': {},
        'oof_samples': int(oof_samples),
        'reason': reason,
    }


def fit_qdm_calibration(
    frame,
    feature_columns,
    bias_columns,
    raw_quantile_columns,
    deterministic_column=None,
    high_wind_threshold=None,
    high_wind_sample_weight=2.0,
    ridge_alpha=15.0,
):
    """Fit QDM references from expanding-window, out-of-sample model forecasts."""
    if frame.empty:
        return _disabled_calibration('no training samples')

    work = frame.reset_index(drop=True)
    dates = work['Date'].astype(str).to_numpy()
    unique_dates = np.array(sorted(set(dates)))
    if len(unique_dates) < MIN_OOF_DATES:
        return _disabled_calibration('not enough distinct dates for time splits')

    features = work[feature_columns].to_numpy(dtype=float)
    biases = work[bias_columns].to_numpy(dtype=float)
    raw_quantiles = work[raw_quantile_columns].to_numpy(dtype=float)
    observations = work['Observed_Peak_Gust_KT'].to_numpy(dtype=float)
    stations = work['Station'].astype(str).to_numpy()
    oof_biases = np.full_like(biases, np.nan, dtype=float)

    splitter = TimeSeriesSplit(n_splits=min(OOF_SPLITS, len(unique_dates) - 1))
    for train_date_indices, test_date_indices in splitter.split(unique_dates):
        train_dates = unique_dates[train_date_indices]
        test_dates = unique_dates[test_date_indices]
        train_mask = np.isin(dates, train_dates)
        test_mask = np.isin(dates, test_dates)
        if int(train_mask.sum()) <= 10:
            continue

        scaler = StandardScaler()
        scaled_train = scaler.fit_transform(features[train_mask])
        scaled_test = scaler.transform(features[test_mask])
        model = Ridge(alpha=ridge_alpha)
        model.fit(scaled_train, biases[train_mask])
        fold_predictions = model.predict(scaled_test)

        if (
            deterministic_column is not None
            and high_wind_threshold is not None
            and deterministic_column in work.columns
        ):
            deterministic = work[deterministic_column].to_numpy(dtype=float)
            high_wind_train = deterministic[train_mask] > high_wind_threshold
            if int(high_wind_train.sum()) > 10:
                weights = np.where(
                    high_wind_train,
                    high_wind_sample_weight,
                    1.0,
                )
                high_wind_model = Ridge(alpha=ridge_alpha)
                high_wind_model.fit(
                    scaled_train,
                    biases[train_mask],
                    sample_weight=weights,
                )
                high_wind_test = deterministic[test_mask] > high_wind_threshold
                if high_wind_test.any():
                    fold_predictions[high_wind_test] = high_wind_model.predict(
                        scaled_test[high_wind_test]
                    )

        oof_biases[test_mask] = fold_predictions

    valid = np.isfinite(oof_biases).all(axis=1)
    oof_count = int(valid.sum())
    if oof_count < MIN_REFERENCE_SAMPLES:
        return _disabled_calibration('not enough out-of-sample forecasts', oof_count)

    oof_dates = dates[valid]
    ordered_oof_dates = np.array(sorted(set(oof_dates)))
    split_index = int(len(ordered_oof_dates) * 0.7)
    if split_index < 1 or split_index >= len(ordered_oof_dates):
        return _disabled_calibration('not enough dates to tune QDM damping', oof_count)

    calibration_dates = ordered_oof_dates[:split_index]
    tuning_mask = valid & np.isin(dates, calibration_dates)
    validation_mask = valid & ~np.isin(dates, calibration_dates)
    if int(tuning_mask.sum()) < MIN_REFERENCE_SAMPLES or int(validation_mask.sum()) < MIN_REFERENCE_SAMPLES:
        return _disabled_calibration('not enough calibration or validation samples', oof_count)

    oof_predictions = np.maximum(
        0.0,
        raw_quantiles[valid] + np.clip(oof_biases[valid], -12.0, 12.0),
    )
    valid_observations = observations[valid]
    valid_stations = stations[valid]
    tuning_relative_mask = tuning_mask[valid]
    validation_relative_mask = validation_mask[valid]

    tuning_references = _fit_references(
        oof_predictions[tuning_relative_mask],
        valid_observations[tuning_relative_mask],
        valid_stations[tuning_relative_mask],
        MIN_REFERENCE_SAMPLES,
    )
    if any(reference is None for reference in tuning_references['pooled']):
        return _disabled_calibration('insufficient pooled QDM reference data', oof_count)

    validation_predictions = oof_predictions[validation_relative_mask]
    validation_observations = valid_observations[validation_relative_mask]
    validation_stations = valid_stations[validation_relative_mask]
    validation_qdm = _map_predictions(
        validation_predictions,
        validation_stations,
        tuning_references,
    )
    baseline_score = _pinball_score(
        _project_rows(validation_predictions),
        validation_observations,
    )

    best_weight = 0.0
    best_score = baseline_score
    for weight in QDM_WEIGHTS[1:]:
        blended = (
            (1.0 - weight) * validation_predictions
            + weight * validation_qdm
        )
        score = _pinball_score(
            _project_rows(blended),
            validation_observations,
        )
        if score < best_score:
            best_weight = float(weight)
            best_score = score

    final_references = _fit_references(
        oof_predictions,
        valid_observations,
        valid_stations,
        MIN_REFERENCE_SAMPLES,
    )
    return {
        'version': 1,
        'weight': best_weight,
        'pooled': final_references['pooled'],
        'by_station': final_references['by_station'],
        'oof_samples': oof_count,
        'baseline_pinball': baseline_score,
        'qdm_pinball': best_score,
        'tuning_samples': int(validation_mask.sum()),
    }


def apply_qdm_calibration(adjusted_quantiles, station, calibration):
    """Apply a trained, damped QDM mapping and remove any residual crossings."""
    adjusted = np.asarray(adjusted_quantiles, dtype=float)
    if adjusted.ndim != 1 or len(adjusted) != len(QUANTILE_LEVELS):
        raise ValueError('adjusted_quantiles must contain five ordered quantiles')
    if not np.isfinite(adjusted).all():
        raise ValueError('adjusted quantiles must contain only finite values')
    adjusted = np.maximum(adjusted, 0.0)

    if not calibration or not calibration.get('pooled'):
        return project_non_decreasing(adjusted)

    references = {
        'pooled': calibration['pooled'],
        'by_station': calibration.get('by_station', {}),
    }
    mapped = _map_predictions(
        adjusted.reshape(1, -1),
        np.asarray([str(station)]),
        references,
    )[0]
    weight = float(np.clip(calibration.get('weight', 0.0), 0.0, 1.0))
    blended = (1.0 - weight) * adjusted + weight * mapped
    return project_non_decreasing(blended)

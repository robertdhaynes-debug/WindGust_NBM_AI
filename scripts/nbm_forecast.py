"""Parse NBM text bulletins into station forecast rows."""

import re


NBM_PERCENTILE_FEATURES = {
    'G24P1': '10th (G24P1)',
    'G24P2': '25th (G24P2)',
    'G24P5': 'Median (G24P5)',
    'G24P7': '75th (G24P7)',
    'G24P9': '90th (G24P9)',
}


def parse_nbm_forecast(content, date_target, forecast_offset_days=0):
    records = []
    value_index = forecast_offset_days + 1
    date_text = date_target.strftime('%Y-%m-%d')

    for station in ('BTV', 'RUT', 'MPV', 'SLK', 'MSS', 'PBG'):
        lookup_name = f'K{station}'
        station_regex = re.compile(
            rf"^[ \t]*{re.escape(lookup_name)}[ \t]+NBM\b.*?"
            rf"(?=^[ \t]*[A-Z0-9]{{3,6}}[ \t]+NBM\b|\Z)",
            re.MULTILINE | re.DOTALL,
        )
        match = station_regex.search(content)
        if not match:
            continue

        station_forecast = {'Date': date_text, 'Station': station}
        for line in match.group().splitlines():
            parts = [part for part in line.split() if part != '|']
            if len(parts) <= value_index:
                continue

            param = parts[0]
            feature = NBM_PERCENTILE_FEATURES.get(param)
            if feature and feature not in station_forecast:
                try:
                    station_forecast[feature] = int(parts[value_index])
                except ValueError:
                    continue

        if all(
            feature in station_forecast
            for feature in NBM_PERCENTILE_FEATURES.values()
        ):
            records.append(station_forecast)
    return records


def parse_nbm_deterministic(content, forecast_offset_days=0):
    """Parse each station's maximum NBE GST across the matching 24-hour pair."""
    records = {}
    first_value = forecast_offset_days * 2

    for station in ('BTV', 'RUT', 'MPV', 'SLK', 'MSS', 'PBG'):
        station_regex = re.compile(
            rf"^[ \t]*K{station}[ \t]+NBM\b.*?"
            rf"(?=^[ \t]*[A-Z0-9]{{3,8}}[ \t]+NBM\b|\Z)",
            re.MULTILINE | re.DOTALL,
        )
        match = station_regex.search(content)
        if not match:
            continue

        gust_values = None
        for line in match.group().splitlines():
            parts = [part for part in line.replace('|', ' ').split() if part]
            if parts and parts[0] == 'GST':
                try:
                    gust_values = [
                        int(value)
                        for value in parts[1:][first_value:first_value + 2]
                    ]
                except ValueError:
                    gust_values = None
                break

        valid_values = [
            value for value in gust_values or []
            if value >= 0
        ]
        if valid_values:
            records[station] = max(valid_values)

    return records

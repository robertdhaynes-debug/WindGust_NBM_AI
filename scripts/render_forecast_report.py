"""Render a validated forecast payload as a static HTML report and CSV."""

import argparse
import csv
import html
import json
import math
from pathlib import Path

if __package__:
    from .validate_forecast import (
        validate_forecast_payload,
        validate_forecast_verification_archive,
    )
else:
    from validate_forecast import (
        validate_forecast_payload,
        validate_forecast_verification_archive,
    )


FIXED_COLUMNS = ('Forecast_Date', 'Forecast_Day', 'Station')


def _axis_max(values):
    maximum = max(values, default=0)
    if maximum <= 0:
        return 10
    step = maximum / 4
    magnitude = 10 ** math.floor(math.log10(step))
    for multiplier in (1, 2, 2.5, 5, 10):
        tick_step = multiplier * magnitude
        if tick_step >= step:
            return tick_step * 4
    return magnitude * 4


def _axis_ticks(axis_max, plot_x, plot_width, plot_top, plot_bottom, label_y):
    elements = []
    for index in range(5):
        value = axis_max * index / 4
        x = plot_x + plot_width * index / 4
        elements.append(
            f'<line class="chart-grid" x1="{x:.1f}" y1="{plot_top}" '
            f'x2="{x:.1f}" y2="{plot_bottom}"/>'
            f'<text class="chart-axis-label" x="{x:.1f}" y="{label_y}" '
            f'text-anchor="middle">{value:g}</text>'
        )
    return ''.join(elements)


def _deterministic_chart(row):
    fields = ('Raw_Det_Gust_KT', 'AI_Adjusted_Det_Gust_KT')
    if not all(field in row for field in fields):
        return '<p class="empty-note">Deterministic guidance unavailable.</p>'

    plot_x = 92
    plot_width = 236
    labels = [('Raw NBM', fields[0], 'raw'), ('AI-adjusted', fields[1], 'adjusted')]
    axis_max = _axis_max(row[field] for _, field, _ in labels)
    ticks = _axis_ticks(axis_max, plot_x, plot_width, 15, 80, 92)
    bars = []
    for y, (label, field, css_class) in zip((30, 56), labels):
        width = row[field] / axis_max * plot_width
        bars.append(
            f'<text class="chart-row-label" x="8" y="{y + 10}">{label}</text>'
            f'<rect class="deterministic-bar {css_class}" x="{plot_x}" '
            f'y="{y}" width="{width:.1f}" height="13" rx="4"/>'
            f'<text class="chart-value-label" '
            f'x="{min(plot_x + width + 5, 335):.1f}" y="{y + 10}">'
            f'{row[field]:g}</text>'
        )
    return (
        '<svg class="mini-chart" viewBox="0 0 360 98" role="img" '
        'aria-label="NBM deterministic gusts in knots">'
        f'{ticks}{"".join(bars)}</svg>'
    )


def _probabilistic_chart(row, prefix, label, axis_max):
    percentiles = ('10th', '25th', 'Median', '75th', '90th')
    values = [row[f'{prefix}_{percentile}_KT'] for percentile in percentiles]
    plot_x = 14
    plot_width = 332
    plot_top = 24
    plot_bottom = 49
    ticks = _axis_ticks(axis_max, plot_x, plot_width, plot_top, plot_bottom, 68)
    x_values = [
        plot_x + value / axis_max * plot_width
        for value in values
    ]
    return (
        f'<svg class="mini-chart percentile-chart {prefix.lower()}" '
        'viewBox="0 0 360 78" role="img" '
        f'aria-label="{html.escape(label)} 10th to 90th percentile range and median">'
        f'{ticks}'
        f'<line class="percentile-range" x1="{x_values[0]:.1f}" '
        f'x2="{x_values[4]:.1f}" y1="37" y2="37"/>'
        f'<rect class="percentile-box" x="{x_values[1]:.1f}" y="29" '
        f'width="{max(x_values[3] - x_values[1], 1):.1f}" height="16" rx="3"/>'
        f'<line class="percentile-median" x1="{x_values[2]:.1f}" '
        f'x2="{x_values[2]:.1f}" y1="25" y2="49"/>'
        '</svg>'
    )


def _probabilistic_series(row, prefix, label, axis_max):
    return (
        '<div class="percentile-series">'
        f'<h5>{html.escape(label)}</h5>'
        f'{_percentile_tiles(row, prefix)}'
        f'{_probabilistic_chart(row, prefix, label, axis_max)}'
        '</div>'
    )


def _probabilistic_charts(row):
    percentiles = ('10th', '25th', 'Median', '75th', '90th')
    axis_max = _axis_max(
        row[f'{prefix}_{percentile}_KT']
        for prefix in ('AI_Adjusted', 'Raw')
        for percentile in percentiles
    )
    return ''.join(
        _probabilistic_series(row, prefix, label, axis_max)
        for prefix, label in (
            ('AI_Adjusted', 'AI-adjusted (ML)'),
            ('Raw', 'NBM'),
        )
    )


def _verification_chart(row):
    values = [
        row[f'AI_Adjusted_{percentile}_KT']
        for percentile in ('10th', '25th', 'Median', '75th', '90th')
    ]
    values.append(row['Observed_Peak_Gust_KT'])
    axis_max = _axis_max(values)
    plot_x = 14
    plot_width = 332
    plot_top = 22
    plot_bottom = 47
    ticks = _axis_ticks(axis_max, plot_x, plot_width, plot_top, plot_bottom, 67)
    x_values = [
        plot_x + value / axis_max * plot_width
        for value in values
    ]
    observed = row['Observed_Peak_Gust_KT']
    return (
        '<svg class="mini-chart verification-chart" viewBox="0 0 360 78" '
        'role="img" aria-label="Observed gust compared with AI percentiles">'
        f'{ticks}'
        f'<line class="percentile-range" x1="{x_values[0]:.1f}" '
        f'x2="{x_values[4]:.1f}" y1="35" y2="35"/>'
        f'<rect class="percentile-box" x="{x_values[1]:.1f}" y="27" '
        f'width="{max(x_values[3] - x_values[1], 1):.1f}" height="16" rx="3"/>'
        f'<line class="percentile-median" x1="{x_values[2]:.1f}" '
        f'x2="{x_values[2]:.1f}" y1="23" y2="47"/>'
        f'<circle class="observed-marker" cx="{x_values[5]:.1f}" cy="35" '
        f'r="5"><title>Observed gust {observed:.1f} kt</title></circle>'
        '</svg>'
    )


def _percentile_tiles(row, prefix):
    tiles = []
    for percentile in ('10th', '25th', 'Median', '75th', '90th'):
        value = row[f'{prefix}_{percentile}_KT']
        median_class = ' percentile-median-tile' if percentile == 'Median' else ''
        tiles.append(
            f'<div class="percentile-tile {prefix.lower()}{median_class}">'
            f'<span>{html.escape(percentile)}</span>'
            f'<strong>{value:.1f} kt</strong></div>'
        )
    return f'<div class="percentile-grid">{"".join(tiles)}</div>'


def _forecast_card(row):
    station = html.escape(row['Station'])
    forecast_date = html.escape(row['Forecast_Date'])
    return (
        '<article class="station-card"><header class="station-card-header">'
        f'<h3>{station}</h3><span>{forecast_date}</span></header>'
        '<div class="station-card-body">'
        '<section class="data-panel"><h4>Deterministic gust</h4>'
        '<p class="panel-note">Forecast values in knots (kt)</p>'
        f'{_deterministic_chart(row)}</section>'
        '<section class="data-panel"><h4>Probabilistic gust</h4>'
        '<p class="panel-note">Whiskers: p10–p90 · box: p25–p75 · tick: median</p>'
        f'{_probabilistic_charts(row)}'
        '</section></div></article>'
    )


def _verification_percentile_row(row, prefix, label):
    observed = row['Observed_Peak_Gust_KT']
    tiles = []
    for percentile in ('10th', '25th', 'Median', '75th', '90th'):
        forecast = row[f'{prefix}_{percentile}_KT']
        difference = round(forecast - observed, 1)
        if difference == 0:
            difference = 0.0
        median_class = (
            ' verification-median-value' if percentile == 'Median' else ''
        )
        tiles.append(
            f'<div class="verification-value{median_class}">'
            f'<span>{html.escape(percentile)}</span>'
            f'<strong>{forecast:.1f} kt</strong>'
            f'<small title="Forecast minus observed">{difference:+.1f} kt'
            '</small></div>'
        )
    return (
        '<div class="verification-series">'
        f'<h5>{html.escape(label)}</h5>'
        f'<div class="verification-values">{"".join(tiles)}</div>'
        '</div>'
    )


def _verification_entry(row):
    forecast_date = html.escape(row['Forecast_Date'])
    issued_at = html.escape(row['Forecast_Issued_At_UTC'][:16].replace('T', ' '))
    band = html.escape(row['AI_Percentile_Band'])
    percentile_rows = _verification_percentile_row(
        row,
        'AI_Adjusted',
        'AI-adjusted (ML)',
    )
    if all(
        f'Raw_{percentile}_KT' in row
        for percentile in ('10th', '25th', 'Median', '75th', '90th')
    ):
        percentile_rows += _verification_percentile_row(row, 'Raw', 'Raw NBM')
    return (
        '<section class="verification-entry">'
        '<div class="verification-entry-header">'
        f'<div><strong>{forecast_date}</strong><small>Issued {issued_at} UTC'
        f' · Day {row["Forecast_Day"]}</small></div>'
        f'<span class="observed-value">{row["Observed_Peak_Gust_KT"]:.1f} kt'
        '</span></div>'
        f'{_verification_chart(row)}'
        f'{percentile_rows}'
        f'<p class="percentile-band">Observed band: <strong>{band}</strong></p>'
        '</section>'
    )


def _verification_station_card(station, rows):
    entries = ''.join(
        _verification_entry(row)
        for row in sorted(
            rows,
            key=lambda row: (
                row['Forecast_Date'],
                row['Forecast_Issued_At_UTC'],
            ),
            reverse=True,
        )
    )
    if not entries:
        entries = (
            '<p class="empty-note">No verified observations for this station yet.'
            '</p>'
        )
    return (
        '<article class="station-card"><header class="station-card-header">'
        f'<h3>{html.escape(station)}</h3>'
        f'<span>{len(rows)} verified</span></header>'
        f'<div class="station-card-body verification-list">{entries}</div>'
        '</article>'
    )


def _forecast_panel(day, rows):
    day_rows = [row for row in rows if row['Forecast_Day'] == day]
    forecast_date = html.escape(day_rows[0]['Forecast_Date'])
    cards = ''.join(_forecast_card(row) for row in day_rows)
    return (
        f'<section class="tab-panel" id="forecast-day-{day}" '
        f'aria-labelledby="tab-forecast-day-{day}">'
        f'<div class="panel-heading"><h2>Day {day} forecast</h2>'
        f'<p>Valid {forecast_date} · wind gusts in knots (kt)</p></div>'
        f'<div class="station-grid">{cards}</div></section>'
    )


def _verification_panel(day, archive):
    verified_rows = [
        row for row in archive['forecasts']
        if row['Forecast_Day'] == day and row['Observed_Peak_Gust_KT'] is not None
    ]
    stations = dict.fromkeys(row['Station'] for row in archive['forecasts'])
    cards = ''.join(
        _verification_station_card(
            station,
            [row for row in verified_rows if row['Station'] == station],
        )
        for station in stations
    )
    if not cards:
        cards = '<p class="empty-note">No forecast verification history yet.</p>'
    return (
        f'<section class="tab-panel" id="verification-day-{day}" '
        f'aria-labelledby="tab-verification-day-{day}">'
        f'<div class="panel-heading"><h2>Day {day} verification</h2>'
        '<p>Observed daily gust plotted against the saved AI-adjusted '
        'percentile forecast. Thin line: p10–p90; band: p25–p75; '
        'tick: median; red dot: observation. Each row lists forecast values '
        'in kt and signed forecast-minus-observation differences.</p></div>'
        f'<div class="station-grid">{cards}</div></section>'
    )


def _tab_button(panel_id, label, active=False):
    selected = 'true' if active else 'false'
    return (
        f'<button class="view-tab{" active" if active else ""}" type="button" '
        f'id="tab-{panel_id}" data-panel="{panel_id}" '
        f'aria-controls="{panel_id}" aria-pressed="{selected}">'
        f'{html.escape(label)}</button>'
    )


def _forecast_columns(rows):
    columns = list(FIXED_COLUMNS)
    for row in rows:
        for column in row:
            if column not in columns:
                columns.append(column)
    return columns


def render_forecast_report(payload, output_dir, verification_archive=None):
    validate_forecast_payload(payload)
    if verification_archive is not None:
        validate_forecast_verification_archive(verification_archive)
    rows = payload['forecasts']
    columns = _forecast_columns(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / 'forecast.csv').open('w', encoding='utf-8', newline='') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / 'forecast.json').open('w', encoding='utf-8') as json_file:
        json.dump(payload, json_file, indent=2, allow_nan=False)
        json_file.write('\n')
    if verification_archive is not None:
        with (output_dir / 'verification.json').open(
            'w',
            encoding='utf-8',
        ) as json_file:
            json.dump(verification_archive, json_file, indent=2, allow_nan=False)
            json_file.write('\n')

    generated_at = html.escape(str(payload['generated_at_utc']))
    verification_download = (
        '<a href="verification.json">Download verification history JSON</a>'
        if verification_archive is not None
        else ''
    )
    tabs = [
        _tab_button(f'forecast-day-{day}', f'Day {day} Forecast', active=day == 1)
        for day in (1, 2, 3)
    ]
    panels = [_forecast_panel(day, rows) for day in (1, 2, 3)]
    if verification_archive is not None:
        tabs.append('<span class="tab-divider" aria-hidden="true"></span>')
        tabs.extend(
            _tab_button(f'verification-day-{day}', f'Day {day} Verification')
            for day in (1, 2, 3)
        )
        panels.extend(
            _verification_panel(day, verification_archive)
            for day in (1, 2, 3)
        )

    report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Wind Gust Forecast</title>
  <style>
    :root {{ color-scheme: dark; font-family: system-ui, sans-serif; color: #e2e8f0; background: #0f172a; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; min-height: 100vh; background: #0f172a; }}
    [hidden] {{ display: none !important; }}
    .dashboard {{ max-width: 1500px; margin: 0 auto; padding: 2rem clamp(1rem, 4vw, 3.5rem) 4rem; }}
    .dashboard-header {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 1.5rem; padding-bottom: 1.5rem; border-bottom: 1px solid #263449; }}
    .eyebrow {{ color: #34d399; font-size: .72rem; font-weight: 900; letter-spacing: .16em; text-transform: uppercase; }}
    h1 {{ margin: .4rem 0 0; color: #fff; font-size: clamp(1.8rem, 4vw, 2.5rem); letter-spacing: -.04em; }}
    .subtitle {{ margin: .6rem 0 0; color: #94a3b8; font-size: .9rem; }}
    .downloads {{ display: flex; flex-wrap: wrap; justify-content: flex-end; gap: .5rem; }}
    .downloads a {{ padding: .6rem .8rem; color: #cbd5e1; text-decoration: none; font-size: .78rem; font-weight: 700; border: 1px solid #334155; border-radius: .7rem; background: #1e293b; }}
    .downloads a:hover {{ color: #fff; background: #334155; }}
    .view-tabs {{ display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; margin: 1.5rem 0; padding-bottom: 1rem; border-bottom: 1px solid #263449; }}
    .view-tab {{ padding: .7rem .9rem; color: #94a3b8; font-size: .83rem; font-weight: 800; border: 1px solid #334155; border-radius: .75rem; background: #1e293b99; cursor: pointer; }}
    .view-tab:hover {{ color: #f8fafc; background: #1e293b; }}
    .view-tab.active {{ color: #fff; border-color: #4f46e5; background: #4f46e5; box-shadow: 0 4px 12px #312e8155; }}
    .view-tab:focus-visible, .downloads a:focus-visible {{ outline: 2px solid #34d399; outline-offset: 2px; }}
    .tab-divider {{ width: 1px; height: 2rem; margin: 0 .35rem; background: #334155; }}
    .panel-heading {{ margin: 0 0 1.2rem; }}
    .panel-heading h2 {{ margin: 0; color: #fff; font-size: 1.25rem; letter-spacing: -.02em; }}
    .panel-heading p {{ margin: .4rem 0 0; color: #94a3b8; font-size: .85rem; }}
    .station-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); align-items: start; gap: 1.1rem; }}
    .station-card {{ min-width: 0; overflow: hidden; border: 1px solid #334155aa; border-radius: 1rem; background: #1e293b; box-shadow: 0 12px 28px #02061733; }}
    .station-card-header {{ display: flex; justify-content: space-between; align-items: center; gap: .75rem; padding: .85rem 1rem; border-bottom: 1px solid #334155aa; background: #0b1325; }}
    .station-card-header h3 {{ margin: 0; color: #f8fafc; font-size: 1.1rem; font-weight: 900; letter-spacing: .04em; }}
    .station-card-header span {{ color: #94a3b8; font-size: .75rem; font-weight: 700; }}
    .station-card-body {{ display: grid; gap: .8rem; padding: .9rem; }}
    .data-panel {{ min-width: 0; padding: .8rem; border: 1px solid #33415588; border-radius: .8rem; background: #0f172a99; }}
    .data-panel h4 {{ margin: 0; color: #38bdf8; font-size: .68rem; font-weight: 900; letter-spacing: .12em; text-transform: uppercase; }}
    .panel-note {{ margin: .25rem 0 .25rem; color: #64748b; font-size: .72rem; }}
    .mini-chart {{ display: block; width: 100%; height: auto; overflow: visible; }}
    .chart-grid {{ stroke: #334155; stroke-width: 1; }}
    .chart-axis-label {{ fill: #64748b; font-size: 9px; }}
    .chart-row-label {{ fill: #cbd5e1; font-size: 10px; }}
    .chart-value-label {{ fill: #e2e8f0; font-size: 10px; font-weight: 700; }}
    .deterministic-bar.raw {{ fill: #64748b; }}
    .deterministic-bar.adjusted {{ fill: #34d399; }}
    .percentile-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .3rem; margin-top: .55rem; }}
    .percentile-tile {{ display: flex; min-width: 0; flex-direction: column; align-items: center; gap: .2rem; padding: .45rem .15rem; border: 1px solid #33415588; border-radius: .45rem; background: #02061766; }}
    .percentile-tile span, .verification-value span {{ color: #94a3b8; font-size: .58rem; font-weight: 800; letter-spacing: .04em; text-transform: uppercase; }}
    .percentile-tile strong {{ color: #cbd5e1; font-family: ui-monospace, monospace; font-size: .82rem; }}
    .percentile-series {{ margin-top: .55rem; }}
    .percentile-series h5 {{ margin: 0; color: #94a3b8; font-size: .65rem; font-weight: 800; }}
    .percentile-tile.raw {{ border-color: #7c3aed55; }}
    .percentile-tile.raw strong {{ color: #c4b5fd; }}
    .percentile-median-tile {{ border-color: #0e749066; background: #082f4966; }}
    .percentile-median-tile span {{ color: #38bdf8; }}
    .percentile-median-tile strong {{ color: #fff; }}
    .percentile-range {{ stroke: #38bdf8; stroke-width: 2.5; }}
    .percentile-box {{ fill: #14b8a6; fill-opacity: .5; }}
    .percentile-chart.raw .percentile-range {{ stroke: #a78bfa; }}
    .percentile-chart.raw .percentile-box {{ fill: #8b5cf6; }}
    .percentile-median {{ stroke: #f8fafc; stroke-width: 2; }}
    .empty-note {{ margin: 0; padding: .7rem; color: #fbbf24; font-size: .78rem; }}
    .verification-list {{ gap: .7rem; }}
    .verification-entry {{ padding: .7rem; border: 1px solid #33415588; border-radius: .75rem; background: #0f172a99; }}
    .verification-entry-header {{ display: flex; justify-content: space-between; align-items: center; gap: .5rem; }}
    .verification-entry-header strong {{ display: block; color: #f8fafc; font-size: .82rem; }}
    .verification-entry-header small {{ display: block; margin-top: .2rem; color: #64748b; font-size: .62rem; }}
    .observed-value {{ padding: .35rem .5rem; color: #fda4af; font-family: ui-monospace, monospace; font-size: .8rem; font-weight: 900; white-space: nowrap; border: 1px solid #9f123944; border-radius: .5rem; background: #4c051966; }}
    .observed-marker {{ fill: #fb7185; stroke: #fff; stroke-width: 2; }}
    .verification-series {{ margin-top: .45rem; }}
    .verification-series h5 {{ margin: 0 0 .25rem; color: #94a3b8; font-size: .62rem; font-weight: 800; }}
    .verification-values {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .25rem; }}
    .verification-value {{ display: flex; min-width: 0; flex-direction: column; align-items: center; gap: .15rem; padding: .35rem .1rem; border-radius: .35rem; background: #02061755; }}
    .verification-value strong {{ color: #e2e8f0; font-family: ui-monospace, monospace; font-size: .7rem; }}
    .verification-value small {{ color: #94a3b8; font-family: ui-monospace, monospace; font-size: .55rem; white-space: nowrap; }}
    .verification-median-value {{ outline: 1px solid #0e749066; }}
    .percentile-band {{ margin: .5rem 0 0; color: #94a3b8; font-size: .68rem; }}
    .percentile-band strong {{ color: #fda4af; }}
    footer {{ margin-top: 2rem; padding-top: 1rem; color: #64748b; font-size: .75rem; text-align: center; border-top: 1px solid #263449; }}
    @media (max-width: 1050px) {{ .station-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 680px) {{
      .dashboard {{ padding-top: 1.3rem; }}
      .dashboard-header {{ align-items: flex-start; flex-direction: column; }}
      .downloads {{ justify-content: flex-start; }}
      .station-grid {{ grid-template-columns: minmax(0, 1fr); }}
      .view-tabs {{ gap: .4rem; }}
      .view-tab {{ padding: .6rem .7rem; font-size: .75rem; }}
      .tab-divider {{ display: none; }}
    }}
  </style>
</head>
<body>
  <div class="dashboard">
    <header class="dashboard-header">
      <div>
        <div class="eyebrow">NBM + Machine Learning</div>
        <h1>Wind Gust Forecast</h1>
        <p class="subtitle">Generated {generated_at} · Values in knots (kt)</p>
      </div>
      <nav class="downloads" aria-label="Download forecast data">
      <a href="forecast.csv">Download CSV</a>
      <a href="forecast.json">Download JSON</a>
      {verification_download}
      </nav>
    </header>
    <nav class="view-tabs" aria-label="Forecast views">
      {''.join(tabs)}
    </nav>
    <main>
      {''.join(panels)}
    </main>
    <footer>Forecast guidance for the Northern New York and Vermont stations.</footer>
  </div>
  <script>
    document.querySelectorAll('.tab-panel').forEach((panel) => {{
      panel.hidden = panel.id !== 'forecast-day-1';
    }});
    document.querySelectorAll('.view-tab').forEach((button) => {{
      button.addEventListener('click', () => {{
        const selectedPanel = button.dataset.panel;
        document.querySelectorAll('.view-tab').forEach((tab) => {{
          const active = tab === button;
          tab.classList.toggle('active', active);
          tab.setAttribute('aria-pressed', String(active));
        }});
        document.querySelectorAll('.tab-panel').forEach((panel) => {{
          panel.hidden = panel.id !== selectedPanel;
        }});
      }});
    }});
  </script>
</body>
</html>
"""
    (output_dir / 'index.html').write_text(report, encoding='utf-8')
    (output_dir / 'wind_gust_forecast.html').write_text(report, encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast-json', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--verification-json', type=Path)
    args = parser.parse_args(argv)

    with args.forecast_json.open(encoding='utf-8') as input_file:
        payload = json.load(input_file)
    verification_archive = None
    if args.verification_json is not None:
        with args.verification_json.open(encoding='utf-8') as input_file:
            verification_archive = json.load(input_file)
    render_forecast_report(payload, args.output_dir, verification_archive)
    print(f'Wrote static forecast report and data files to {args.output_dir}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

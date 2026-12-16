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


def _chart_axis(axis_max, plot_x, plot_width, plot_top, plot_bottom):
    ticks = []
    for index in range(5):
        value = axis_max * index / 4
        x = plot_x + plot_width * index / 4
        ticks.append(
            f'<line class="grid-line" x1="{x:.1f}" y1="{plot_top}" '
            f'x2="{x:.1f}" y2="{plot_bottom}"/>'
            f'<text class="axis-label" x="{x:.1f}" y="{plot_top - 8}" '
            f'text-anchor="middle">{value:g}</text>'
        )
    return ''.join(ticks)


def _deterministic_chart(day_rows):
    available_rows = [
        row for row in day_rows
        if 'Raw_Det_Gust_KT' in row and 'AI_Adjusted_Det_Gust_KT' in row
    ]
    if not available_rows:
        return '<p class="chart-unavailable">Deterministic gust guidance is unavailable for this day.</p>'

    plot_x = 155
    plot_width = 700
    plot_top = 38
    row_height = 42
    plot_bottom = plot_top + len(available_rows) * 2 * row_height
    axis_max = _axis_max([
        row[field]
        for row in available_rows
        for field in ('Raw_Det_Gust_KT', 'AI_Adjusted_Det_Gust_KT')
    ])
    axis = _chart_axis(axis_max, plot_x, plot_width, plot_top, plot_bottom)
    bars = []
    for index, row in enumerate(available_rows):
        for offset, field, label, css_class in (
            (0, 'Raw_Det_Gust_KT', 'Raw', 'raw'),
            (1, 'AI_Adjusted_Det_Gust_KT', 'AI-adjusted', 'adjusted'),
        ):
            y = plot_top + (index * 2 + offset) * row_height + 8
            width = row[field] / axis_max * plot_width
            bars.append(
                f'<text class="row-label" x="12" y="{y + 13}">'
                f'{html.escape(row["Station"])} · {label}</text>'
                f'<rect class="bar {css_class}" x="{plot_x}" y="{y}" '
                f'width="{width:.1f}" height="18" rx="4"/>'
                f'<text class="value-label" x="{min(plot_x + width + 7, 884):.1f}" '
                f'y="{y + 13}">{row[field]:g}</text>'
            )
    return (
        f'<div class="chart-scroll"><svg class="chart" viewBox="0 0 900 '
        f'{plot_bottom + 12}" role="img" aria-label="Deterministic gust forecast '
        f'by station in knots">{axis}{"".join(bars)}</svg></div>'
    )


def _probabilistic_chart(day_rows):
    plot_x = 155
    plot_width = 700
    plot_top = 38
    row_height = 42
    plot_bottom = plot_top + len(day_rows) * 2 * row_height
    fields = [
        f'{prefix}_{percentile}_KT'
        for prefix in ('Raw', 'AI_Adjusted')
        for percentile in ('10th', '90th')
    ]
    axis_max = _axis_max(row[field] for row in day_rows for field in fields)
    axis = _chart_axis(axis_max, plot_x, plot_width, plot_top, plot_bottom)
    ranges = []
    for index, row in enumerate(day_rows):
        for offset, prefix, label, css_class in (
            (0, 'Raw', 'Raw', 'raw'),
            (1, 'AI_Adjusted', 'AI-adjusted', 'adjusted'),
        ):
            y = plot_top + (index * 2 + offset) * row_height + 8
            low = row[f'{prefix}_10th_KT'] / axis_max * plot_width
            high = row[f'{prefix}_90th_KT'] / axis_max * plot_width
            inner_low = row[f'{prefix}_25th_KT'] / axis_max * plot_width
            inner_high = row[f'{prefix}_75th_KT'] / axis_max * plot_width
            median = row[f'{prefix}_Median_KT'] / axis_max * plot_width
            ranges.append(
                f'<text class="row-label" x="12" y="{y + 13}">'
                f'{html.escape(row["Station"])} · {label}</text>'
                f'<line class="range {css_class}" x1="{plot_x + low:.1f}" '
                f'x2="{plot_x + high:.1f}" y1="{y + 9}" y2="{y + 9}"/>'
                f'<rect class="range-box {css_class}" x="{plot_x + inner_low:.1f}" '
                f'y="{y + 3}" width="{max(inner_high - inner_low, 1):.1f}" '
                f'height="12" rx="2"/>'
                f'<line class="median" x1="{plot_x + median:.1f}" '
                f'x2="{plot_x + median:.1f}" y1="{y}" y2="{y + 18}"/>'
            )
    return (
        f'<div class="chart-scroll"><svg class="chart" viewBox="0 0 900 '
        f'{plot_bottom + 12}" role="img" aria-label="Probabilistic gust forecast '
        f'by station in knots; whiskers show the 10th to 90th percentiles, boxes '
        f'show the 25th to 75th percentiles, and ticks show the median">'
        f'{axis}{"".join(ranges)}</svg></div>'
    )


def _verification_chart(day, rows):
    plot_x = 245
    plot_width = 640
    plot_top = 38
    row_height = 30
    plot_bottom = plot_top + len(rows) * row_height
    values = [
        row[field]
        for row in rows
        for field in (
            'AI_Adjusted_10th_KT',
            'AI_Adjusted_25th_KT',
            'AI_Adjusted_Median_KT',
            'AI_Adjusted_75th_KT',
            'AI_Adjusted_90th_KT',
            'Observed_Peak_Gust_KT',
        )
    ]
    axis_max = _axis_max(values)
    axis = _chart_axis(axis_max, plot_x, plot_width, plot_top, plot_bottom)
    marks = []
    for index, row in enumerate(rows):
        y = plot_top + index * row_height + 6

        def x(value):
            return plot_x + value / axis_max * plot_width

        issued = html.escape(row['Forecast_Issued_At_UTC'][:10])
        label = f'{row["Forecast_Date"]} · {row["Station"]} · issued {issued}'
        low = x(row['AI_Adjusted_10th_KT'])
        high = x(row['AI_Adjusted_90th_KT'])
        inner_low = x(row['AI_Adjusted_25th_KT'])
        inner_high = x(row['AI_Adjusted_75th_KT'])
        median = x(row['AI_Adjusted_Median_KT'])
        observed = x(row['Observed_Peak_Gust_KT'])
        marks.append(
            f'<text class="verification-row-label" x="10" y="{y + 13}">'
            f'{label}</text>'
            f'<line class="verification-range" x1="{low:.1f}" '
            f'x2="{high:.1f}" y1="{y + 9}" y2="{y + 9}"/>'
            f'<rect class="verification-box" x="{inner_low:.1f}" '
            f'y="{y + 3}" width="{max(inner_high - inner_low, 1):.1f}" '
            f'height="12" rx="2"/>'
            f'<line class="verification-median" x1="{median:.1f}" '
            f'x2="{median:.1f}" y1="{y}" y2="{y + 18}"/>'
            f'<circle class="verification-observed" cx="{observed:.1f}" '
            f'cy="{y + 9}" r="5"><title>Observed gust '
            f'{row["Observed_Peak_Gust_KT"]:.1f} kt</title></circle>'
        )
    return (
        f'<div class="chart-scroll"><svg class="verification-chart" '
        f'viewBox="0 0 920 {plot_bottom + 12}" role="img" '
        f'aria-label="Day {day} lead forecasts: AI percentile ranges and '
        f'observed gusts in knots">{axis}{"".join(marks)}</svg></div>'
    )


def _verification_lead_section(day, verified_rows):
    day_rows = sorted(
        verified_rows,
        key=lambda row: (row['Forecast_Date'], row['Station']),
        reverse=True,
    )
    if not day_rows:
        content = '<p>No verified observations for this forecast lead yet.</p>'
    else:
        headings = (
            'Forecast issued',
            'Valid date',
            'Station',
            'Observed gust (kt)',
            'AI p10',
            'AI p25',
            'AI median',
            'AI p75',
            'AI p90',
            'Observed percentile band',
        )
        header_html = ''.join(
            f'<th scope="col">{html.escape(heading)}</th>'
            for heading in headings
        )
        body_rows = []
        for row in day_rows:
            cells = (
                row['Forecast_Issued_At_UTC'],
                row['Forecast_Date'],
                row['Station'],
                f"{row['Observed_Peak_Gust_KT']:.1f}",
                f"{row['AI_Adjusted_10th_KT']:.1f}",
                f"{row['AI_Adjusted_25th_KT']:.1f}",
                f"{row['AI_Adjusted_Median_KT']:.1f}",
                f"{row['AI_Adjusted_75th_KT']:.1f}",
                f"{row['AI_Adjusted_90th_KT']:.1f}",
                row['AI_Percentile_Band'],
            )
            body_rows.append(
                '<tr>'
                + ''.join(
                    f'<td>{html.escape(str(value))}</td>' for value in cells
                )
                + '</tr>'
            )
        content = (
            '<p class="chart-note">10th–90th range: thin line; 25th–75th: '
            'filled band; median: vertical tick; observation: red dot.</p>'
            f'{_verification_chart(day, day_rows)}'
            '<div class="table-scroll"><table><thead><tr>'
            f'{header_html}</tr></thead><tbody>{"".join(body_rows)}'
            '</tbody></table></div>'
        )
    return (
        f'<details class="verification-lead"{" open" if day == 1 else ""}>'
        f'<summary>Day {day} forecast lead · {len(day_rows)} verified</summary>'
        f'<div class="verification-lead-content">{content}</div></details>'
    )


def _verification_section(archive):
    archived_rows = archive['forecasts']
    verified_rows = [
        row for row in archived_rows
        if row['Observed_Peak_Gust_KT'] is not None
    ]
    pending_count = len(archived_rows) - len(verified_rows)
    lead_sections = ''.join(
        _verification_lead_section(
            day,
            [row for row in verified_rows if row['Forecast_Day'] == day],
        )
        for day in (1, 2, 3)
    )
    return (
        '<details class="verification-card"><summary>'
        f'Recent forecast verification · {len(verified_rows)} verified · '
        f'{pending_count} awaiting observations · rolling 30 days'
        '</summary><div class="verification-content">'
        '<p>Each lead is matched to its saved AI-adjusted forecast vintage. '
        'The red dot shows the observed daily gust against the forecast '
        'percentiles (kt).</p>'
        f'{lead_sections}</div></details>'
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
    day_sections = []
    for day in (1, 2, 3):
        day_rows = [row for row in rows if row['Forecast_Day'] == day]
        day_columns = [
            column for column in columns
            if any(column in row for row in day_rows)
        ]
        date = html.escape(str(day_rows[0]['Forecast_Date']))
        headers = ''.join(
            f'<th scope="col">{html.escape(column.replace("_", " "))}</th>'
            for column in day_columns
        )
        body_rows = []
        for row in day_rows:
            cells = ''.join(
                f'<td>{html.escape(str(row.get(column, "—")))}</td>'
                for column in day_columns
            )
            body_rows.append(f'<tr>{cells}</tr>')
        day_sections.append(
            f'<details class="day-card"{" open" if day == 1 else ""}>'
            f'<summary>Day {day} · {date}</summary><div class="day-content">'
            f'<section class="chart-panel"><h3>Deterministic gust</h3>'
            f'<p class="chart-note">Raw and AI-adjusted gust forecasts (kt).</p>'
            f'{_deterministic_chart(day_rows)}</section>'
            f'<section class="chart-panel"><h3>Probabilistic gust</h3>'
            f'<p class="chart-note">Whiskers: 10th–90th percentile; box: '
            f'25th–75th; marker: median (kt).</p>'
            f'{_probabilistic_chart(day_rows)}</section>'
            f'<details class="table-details"><summary>Show forecast values</summary>'
            f'<div class="table-scroll"><table><thead><tr>{headers}</tr></thead>'
            f'<tbody>{"".join(body_rows)}</tbody></table></div></details>'
            f'</div></details>'
        )

    report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Wind Gust Forecast</title>
  <style>
    :root {{ color-scheme: light; font-family: system-ui, sans-serif; color: #172033; background: #f3f6fb; }}
    body {{ margin: 0; }}
    header {{ padding: 2rem clamp(1rem, 5vw, 4rem); color: white; background: linear-gradient(120deg, #123b68, #167d9a); }}
    h1 {{ margin: 0 0 .4rem; }}
    header p {{ margin: 0; }}
    main {{ max-width: 1400px; margin: 1.5rem auto; padding: 0 1rem 2rem; }}
    .downloads {{ display: flex; flex-wrap: wrap; gap: .75rem; margin-bottom: 1rem; }}
    .downloads a {{ color: #075985; }}
    .day-card {{ margin: 1rem 0; overflow: hidden; border: 1px solid #dce3ed; border-radius: 12px; background: white; box-shadow: 0 4px 14px rgb(22 43 77 / 6%); }}
    .day-card > summary {{ padding: 1rem 1.2rem; font-size: 1.1rem; font-weight: 650; cursor: pointer; background: #eaf1f8; }}
    .day-card > summary:hover, .table-details > summary:hover {{ background: #e1ebf5; }}
    .verification-card {{ margin: 1.5rem 0; overflow: hidden; border: 1px solid #dce3ed; border-radius: 12px; background: white; }}
    .verification-card > summary {{ padding: 1rem 1.2rem; font-size: 1.05rem; font-weight: 650; cursor: pointer; background: #eaf1f8; }}
    .verification-content {{ padding: .3rem 1.2rem 1.2rem; }}
    .verification-lead {{ margin: .8rem 0; border: 1px solid #e1e7ef; border-radius: 8px; }}
    .verification-lead > summary {{ padding: .7rem; font-weight: 600; cursor: pointer; background: #f8fafc; }}
    .verification-lead-content {{ padding: .6rem; }}
    .day-content {{ padding: .3rem 1.2rem 1.2rem; }}
    .chart-panel {{ margin: 1rem 0 1.4rem; }}
    h3 {{ margin: 0 0 .25rem; font-size: 1rem; }}
    .chart-note, .chart-unavailable {{ margin: .25rem 0 .75rem; color: #657187; font-size: .9rem; }}
    .chart-scroll {{ overflow-x: auto; }}
    .chart {{ display: block; width: 100%; min-width: 700px; height: auto; overflow: visible; }}
    .grid-line {{ stroke: #e5eaf1; stroke-width: 1; }}
    .axis-label {{ fill: #657187; font-size: 12px; }}
    .row-label {{ fill: #344256; font-size: 12px; }}
    .value-label {{ fill: #344256; font-size: 12px; }}
    .bar.raw, .range.raw {{ fill: #3274a1; stroke: #3274a1; }}
    .bar.adjusted, .range.adjusted {{ fill: #159181; stroke: #159181; }}
    .range {{ stroke-width: 3; }}
    .range-box.raw {{ fill: #3274a1; }}
    .range-box.adjusted {{ fill: #159181; }}
    .median {{ stroke: #172033; stroke-width: 2; }}
    .verification-chart {{ display: block; width: 100%; min-width: 760px; height: auto; }}
    .verification-row-label {{ fill: #344256; font-size: 11px; }}
    .verification-range {{ stroke: #3274a1; stroke-width: 2; }}
    .verification-box {{ fill: #159181; fill-opacity: .45; }}
    .verification-median {{ stroke: #172033; stroke-width: 2; }}
    .verification-observed {{ fill: #c23b32; stroke: white; stroke-width: 2; }}
    .table-details > summary {{ padding: .7rem; color: #075985; cursor: pointer; background: #f8fafc; }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; white-space: nowrap; }}
    th, td {{ padding: .7rem .85rem; border-bottom: 1px solid #e8edf3; text-align: left; }}
    th {{ background: #f8fafc; font-size: .82rem; }}
    tbody tr:last-child td {{ border-bottom: 0; }}
    footer {{ padding: 1rem; color: #657187; text-align: center; font-size: .85rem; }}
  </style>
</head>
<body>
  <header>
    <h1>Wind Gust Forecast</h1>
    <p>Generated: {generated_at} · Forecast values are in knots (kt).</p>
  </header>
  <main>
    <nav class="downloads" aria-label="Download forecast data">
      <a href="forecast.csv">Download CSV</a>
      <a href="forecast.json">Download JSON</a>
      {verification_download}
    </nav>
    {''.join(day_sections)}
    {_verification_section(verification_archive) if verification_archive is not None else ""}
  </main>
  <footer>Forecast guidance for the Northern New York and Vermont stations.</footer>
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

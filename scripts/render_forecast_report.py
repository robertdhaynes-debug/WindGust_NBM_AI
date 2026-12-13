"""Render a validated forecast payload as a static HTML report and CSV."""

import argparse
import csv
import html
import json
from pathlib import Path

if __package__:
    from .validate_forecast import validate_forecast_payload
else:
    from validate_forecast import validate_forecast_payload


FIXED_COLUMNS = ('Forecast_Date', 'Forecast_Day', 'Station')


def _forecast_columns(rows):
    columns = list(FIXED_COLUMNS)
    for row in rows:
        for column in row:
            if column not in columns:
                columns.append(column)
    return columns


def render_forecast_report(payload, output_dir):
    validate_forecast_payload(payload)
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

    generated_at = html.escape(str(payload['generated_at_utc']))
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
            f'<section class="day-card"><h2>Day {day} · {date}</h2>'
            f'<div class="table-scroll"><table><thead><tr>{headers}</tr></thead>'
            f'<tbody>{"".join(body_rows)}</tbody></table></div></section>'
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
    h2 {{ margin: 0; padding: 1rem 1.2rem; font-size: 1.1rem; background: #eaf1f8; }}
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
    </nav>
    {''.join(day_sections)}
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
    args = parser.parse_args(argv)

    with args.forecast_json.open(encoding='utf-8') as input_file:
        payload = json.load(input_file)
    render_forecast_report(payload, args.output_dir)
    print(f'Wrote static forecast report and data files to {args.output_dir}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

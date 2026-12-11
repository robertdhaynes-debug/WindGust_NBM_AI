function doPost(e) {
  try {
    const properties = PropertiesService.getScriptProperties();
    const expectedToken = properties.getProperty('WEBHOOK_TOKEN');
    const spreadsheetId = properties.getProperty('SPREADSHEET_ID');
    const payload = JSON.parse(e.postData.contents);

    if (!expectedToken || payload.token !== expectedToken) {
      return jsonResponse({ ok: false, error: 'Unauthorized' });
    }
    if (!spreadsheetId) {
      return jsonResponse({ ok: false, error: 'SPREADSHEET_ID is not configured' });
    }
    if (!Array.isArray(payload.forecasts)) {
      return jsonResponse({ ok: false, error: 'forecasts must be an array' });
    }
    if (payload.forecasts.some(row => !row || typeof row !== 'object' || Array.isArray(row))) {
      return jsonResponse({ ok: false, error: 'each forecast must be an object' });
    }
    if (payload.forecasts.length === 0) {
      return jsonResponse({ ok: true, rows: 0 });
    }

    const generatedAt = payload.generated_at_utc || new Date().toISOString();
    const rows = payload.forecasts.map(forecast => ({
      ...forecast,
      Generated_At_UTC: generatedAt,
    }));
    const sheetName = 'Forecasts';
    const spreadsheet = SpreadsheetApp.openById(spreadsheetId);
    const sheet = spreadsheet.getSheetByName(sheetName) || spreadsheet.insertSheet(sheetName);
    const lastColumn = sheet.getLastColumn();
    const existingHeaders = lastColumn
      ? sheet.getRange(1, 1, 1, lastColumn).getValues()[0]
      : [];
    const headers = [...existingHeaders];

    rows.forEach(row => {
      Object.keys(row).forEach(key => {
        if (!headers.includes(key)) headers.push(key);
      });
    });

    sheet.getRange(1, 1, 1, headers.length).setValues([headers]);
    const values = rows.map(row => headers.map(header => row[header] ?? ''));
    sheet.getRange(sheet.getLastRow() + 1, 1, values.length, headers.length).setValues(values);

    return jsonResponse({ ok: true, rows: values.length });
  } catch (error) {
    return jsonResponse({ ok: false, error: String(error) });
  }
}

function jsonResponse(value) {
  return ContentService
    .createTextOutput(JSON.stringify(value))
    .setMimeType(ContentService.MimeType.JSON);
}

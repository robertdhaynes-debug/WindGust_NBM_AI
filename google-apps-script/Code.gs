const FORECAST_VERSION_KEY = 'LATEST_FORECAST_VERSION';
const FORECAST_CHUNK_SIZE = 6000;
const MAX_FORECAST_SIZE = 200000;

function doPost(e) {
  try {
    const properties = PropertiesService.getScriptProperties();
    const expectedToken = properties.getProperty('WEBHOOK_TOKEN');
    const payload = JSON.parse(e.postData.contents);

    if (!expectedToken || payload.token !== expectedToken) {
      return jsonResponse({ ok: false, error: 'Unauthorized' });
    }
    if (!Array.isArray(payload.forecasts)) {
      return jsonResponse({ ok: false, error: 'forecasts must be an array' });
    }
    if (payload.forecasts.some(row => !row || typeof row !== 'object' || Array.isArray(row))) {
      return jsonResponse({ ok: false, error: 'each forecast must be an object' });
    }

    const forecastPayload = {
      generated_at_utc: payload.generated_at_utc || new Date().toISOString(),
      forecasts: payload.forecasts,
    };
    const lock = LockService.getScriptLock();
    lock.waitLock(10000);
    try {
      saveLatestForecast_(forecastPayload);
    } finally {
      lock.releaseLock();
    }

    return jsonResponse({ ok: true, rows: forecastPayload.forecasts.length });
  } catch (error) {
    return jsonResponse({ ok: false, error: String(error) });
  }
}

function doGet() {
  const lock = LockService.getScriptLock();
  lock.waitLock(5000);
  let forecastPayload;
  try {
    forecastPayload = loadLatestForecast_();
  } finally {
    lock.releaseLock();
  }

  const template = HtmlService.createTemplateFromFile('Index');
  template.forecastJson = forecastPayload
    ? jsonForHtml_(forecastPayload)
    : 'null';
  return template.evaluate()
    .setTitle('Wind Gust Forecast')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

function saveLatestForecast_(payload) {
  const serialized = JSON.stringify(payload);
  if (serialized.length > MAX_FORECAST_SIZE) {
    throw new Error('Forecast payload exceeds the configured storage limit');
  }

  const properties = PropertiesService.getScriptProperties();
  const previousVersion = properties.getProperty(FORECAST_VERSION_KEY);
  const version = `${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const chunks = [];
  for (let offset = 0; offset < serialized.length; offset += FORECAST_CHUNK_SIZE) {
    chunks.push(serialized.slice(offset, offset + FORECAST_CHUNK_SIZE));
  }

  chunks.forEach((chunk, index) => {
    properties.setProperty(forecastChunkKey_(version, index), chunk);
  });
  properties.setProperty(forecastCountKey_(version), String(chunks.length));
  properties.setProperty(FORECAST_VERSION_KEY, version);

  if (previousVersion) {
    const previousCount = Number(properties.getProperty(forecastCountKey_(previousVersion)) || 0);
    for (let index = 0; index < previousCount; index += 1) {
      properties.deleteProperty(forecastChunkKey_(previousVersion, index));
    }
    properties.deleteProperty(forecastCountKey_(previousVersion));
  }
}

function loadLatestForecast_() {
  const properties = PropertiesService.getScriptProperties();
  const version = properties.getProperty(FORECAST_VERSION_KEY);
  if (!version) return null;

  const count = Number(properties.getProperty(forecastCountKey_(version)) || 0);
  if (!Number.isInteger(count) || count < 1) return null;

  let serialized = '';
  for (let index = 0; index < count; index += 1) {
    const chunk = properties.getProperty(forecastChunkKey_(version, index));
    if (chunk === null) return null;
    serialized += chunk;
  }
  return JSON.parse(serialized);
}

function forecastChunkKey_(version, index) {
  return `FORECAST_${version}_${index}`;
}

function forecastCountKey_(version) {
  return `FORECAST_${version}_COUNT`;
}

function jsonForHtml_(value) {
  return JSON.stringify(value)
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

function jsonResponse(value) {
  return ContentService
    .createTextOutput(JSON.stringify(value))
    .setMimeType(ContentService.MimeType.JSON);
}

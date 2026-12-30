/**
 * Pure-JS WFDB (.dat + .hea) and CSV ECG parser for browser-side inference.
 * Supports WFDB formats 16 (PTB-XL 16-bit LE), 61 (16-bit BE), 212 (MIT-BIH 12-bit packed), and 80 (8-bit).
 */

export function parseWfdbHeader(heaText) {
  const rawLines = heaText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));

  if (rawLines.length < 2) {
    throw new Error('Invalid WFDB .hea header: expected record line and at least one signal line.');
  }

  const recParts = rawLines[0].split(/\s+/);
  const recordName = recParts[0].split('/')[0];
  const numSignals = parseInt(recParts[1], 10);
  const fsToken = recParts[2] || '100';
  const fs = parseFloat(fsToken.split('/')[0]) || 100;
  const numSamples = recParts[3] ? parseInt(recParts[3], 10) : null;

  const signals = [];
  for (let i = 1; i < rawLines.length && signals.length < numSignals; i++) {
    const parts = rawLines[i].split(/\s+/);
    if (parts.length < 2) continue;

    const filename = parts[0];
    const fmt = parseInt(parts[1].split('x')[0].split(':')[0].split('+')[0], 10) || 16;

    // Parse gain token: e.g. "1000.0(0)/mV", "200", "200/mV", "200(0)"
    let gain = 200.0;
    let baseline = null;
    if (parts[2]) {
      const gainStr = parts[2].split('/')[0];
      const parenMatch = gainStr.match(/^([+-]?\d*\.?\d+)\(([+-]?\d+)\)$/);
      if (parenMatch) {
        gain = parseFloat(parenMatch[1]) || 200.0;
        baseline = parseInt(parenMatch[2], 10);
      } else {
        const parsedGain = parseFloat(gainStr);
        if (!Number.isNaN(parsedGain) && parsedGain !== 0) gain = parsedGain;
      }
    }

    const adcZero = parts[4] !== undefined ? parseInt(parts[4], 10) || 0 : 0;
    if (baseline === null) baseline = adcZero;

    const leadName = parts.length >= 9 ? parts.slice(8).join(' ') : `CH${signals.length + 1}`;
    signals.push({
      filename,
      format: fmt,
      gain,
      baseline,
      adcZero,
      leadName,
    });
  }

  if (signals.length === 0) {
    throw new Error('Could not parse any signal channels from .hea header.');
  }

  return { recordName, numSignals: signals.length, fs, numSamples, signals };
}

export function parseWfdbRecord(datArrayBuffer, heaText, startSec = 0, maxDurationSec = 10.0) {
  const header = parseWfdbHeader(heaText);
  const { fs, numSignals, signals } = header;
  const format = signals[0].format;
  const bytes = new Uint8Array(datArrayBuffer);
  const view = new DataView(datArrayBuffer);

  // Estimate total frames from file size if not specified in header
  let totalFramesInFile = header.numSamples;
  if (format === 16 || format === 61) {
    const fileFrames = Math.floor(bytes.byteLength / (2 * numSignals));
    totalFramesInFile = totalFramesInFile ? Math.min(totalFramesInFile, fileFrames) : fileFrames;
  } else if (format === 212) {
    const fileFrames = Math.floor((bytes.byteLength * 2) / (3 * numSignals));
    totalFramesInFile = totalFramesInFile ? Math.min(totalFramesInFile, fileFrames) : fileFrames;
  } else if (format === 80) {
    const fileFrames = Math.floor(bytes.byteLength / numSignals);
    totalFramesInFile = totalFramesInFile ? Math.min(totalFramesInFile, fileFrames) : fileFrames;
  } else {
    throw new Error(`Unsupported WFDB signal format: ${format}. Supported formats: 16, 61, 212, 80.`);
  }

  if (totalFramesInFile < 10) {
    throw new Error('WFDB .dat file is too short or corrupted.');
  }

  let sampFrom = Math.max(0, Math.round(startSec * fs));
  if (sampFrom >= totalFramesInFile) sampFrom = 0;
  const maxFrames = Math.round(maxDurationSec * fs);
  const sampTo = Math.min(totalFramesInFile, sampFrom + maxFrames);
  const frameCount = sampTo - sampFrom;

  // Choose Lead II (or MLII) and Lead V1
  const sigNames = signals.map((s) => s.leadName);
  const warnings = [];

  let idxII = sigNames.indexOf('II');
  let nameII = 'II';
  if (idxII === -1) {
    idxII = sigNames.indexOf('MLII');
    if (idxII !== -1) {
      nameII = 'MLII';
    } else {
      idxII = 0;
      nameII = sigNames[0];
      warnings.push(`Lead II not found; using '${nameII}' as primary channel.`);
    }
  }

  let idxV1 = sigNames.indexOf('V1');
  let nameV1 = 'V1';
  if (idxV1 === -1) {
    if (numSignals > 1) {
      idxV1 = idxII !== 1 ? 1 : 0;
      nameV1 = sigNames[idxV1];
      warnings.push(`Lead V1 not found; using '${nameV1}' as secondary channel.`);
    } else {
      idxV1 = -1;
      nameV1 = 'None (zero-padded)';
      warnings.push('Single-lead record detected; Lead V1 zero-padded.');
    }
  }

  if (totalFramesInFile > frameCount) {
    warnings.push(
      `Long recording (${(totalFramesInFile / fs).toFixed(1)}s) sliced to 10.0s window starting at ${startSec.toFixed(1)}s.`
    );
  }

  const leadII = new Float64Array(frameCount);
  const leadV1 = new Float64Array(frameCount);

  const gII = signals[idxII].gain;
  const bII = signals[idxII].baseline;
  const gV1 = idxV1 >= 0 ? signals[idxV1].gain : 1.0;
  const bV1 = idxV1 >= 0 ? signals[idxV1].baseline : 0;

  if (format === 16 || format === 61) {
    const littleEndian = format === 16;
    for (let f = 0; f < frameCount; f++) {
      const baseSample = (sampFrom + f) * numSignals;
      const rawII = view.getInt16((baseSample + idxII) * 2, littleEndian);
      leadII[f] = (rawII - bII) / gII;
      if (idxV1 >= 0) {
        const rawV1 = view.getInt16((baseSample + idxV1) * 2, littleEndian);
        leadV1[f] = (rawV1 - bV1) / gV1;
      }
    }
  } else if (format === 212) {
    // 212 format packs 2 12-bit signed integers into every 3 bytes
    const readSample212 = (sampleIndex) => {
      const pairIdx = Math.floor(sampleIndex / 2);
      const byteOff = pairIdx * 3;
      if (byteOff + 2 >= bytes.length) return 0;
      const b0 = bytes[byteOff];
      const b1 = bytes[byteOff + 1];
      const b2 = bytes[byteOff + 2];
      let val = sampleIndex % 2 === 0 ? b0 | ((b1 & 0x0f) << 8) : b2 | ((b1 & 0xf0) << 4);
      if (val & 0x800) val -= 0x1000;
      return val;
    };
    for (let f = 0; f < frameCount; f++) {
      const baseSample = (sampFrom + f) * numSignals;
      leadII[f] = (readSample212(baseSample + idxII) - bII) / gII;
      if (idxV1 >= 0) {
        leadV1[f] = (readSample212(baseSample + idxV1) - bV1) / gV1;
      }
    }
  } else if (format === 80) {
    for (let f = 0; f < frameCount; f++) {
      const baseSample = (sampFrom + f) * numSignals;
      leadII[f] = (bytes[baseSample + idxII] - 128 - bII) / gII;
      if (idxV1 >= 0) {
        leadV1[f] = (bytes[baseSample + idxV1] - 128 - bV1) / gV1;
      }
    }
  }

  return {
    leadII,
    leadV1,
    fs,
    leads_used: [nameII, nameV1],
    available_leads: sigNames,
    duration_sec: Number((frameCount / fs).toFixed(2)),
    warnings,
  };
}

export function parseCsvEcg(csvText, fs = 100) {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 50) {
    throw new Error('CSV must contain at least 50 numeric ECG samples.');
  }

  const firstTokens = lines[0].split(/[,\t;]+/).map((t) => t.trim());
  const firstRowNumeric = firstTokens.every((t) => t !== '' && !Number.isNaN(Number(t)));

  let headers = [];
  let startRow = 0;
  if (firstRowNumeric) {
    headers = firstTokens.map((_, idx) => `col_${idx}`);
    startRow = 0;
  } else {
    headers = firstTokens;
    startRow = 1;
  }

  const numCols = headers.length;
  const cols = Array.from({ length: numCols }, () => []);
  for (let r = startRow; r < lines.length; r++) {
    const toks = lines[r].split(/[,\t;]+/);
    if (toks.length < numCols) continue;
    let validRow = true;
    const vals = [];
    for (let c = 0; c < numCols; c++) {
      const v = Number(toks[c]);
      if (Number.isNaN(v)) {
        validRow = false;
        break;
      }
      vals.push(v);
    }
    if (validRow) {
      for (let c = 0; c < numCols; c++) cols[c].push(vals[c]);
    }
  }

  if (cols[0].length < 50) {
    throw new Error('CSV contains fewer than 50 valid numeric rows.');
  }

  const lowerHeaders = headers.map((h) => h.toLowerCase().trim());
  const skipNames = new Set(['time', 't', 'index', 'sample', 'timestamp', 'unnamed: 0']);
  const candidateIdx = headers
    .map((_, i) => i)
    .filter((i) => !skipNames.has(lowerHeaders[i]));
  const availIdx = candidateIdx.length ? candidateIdx : headers.map((_, i) => i);

  let idxII = lowerHeaders.findIndex((h) => h === 'ii' || h === 'lead_ii' || h === 'lead ii');
  let idxV1 = lowerHeaders.findIndex((h) => h === 'v1' || h === 'lead_v1' || h === 'lead v1');

  if (idxII === -1) idxII = availIdx[0];
  if (idxV1 === -1) {
    idxV1 = availIdx.length > 1 ? (availIdx[1] !== idxII ? availIdx[1] : availIdx[0]) : -1;
  }

  const warnings = [];
  const n = cols[idxII].length;
  const leadII = Float64Array.from(cols[idxII]);
  let leadV1;
  let nameV1;
  if (idxV1 >= 0) {
    leadV1 = Float64Array.from(cols[idxV1]);
    nameV1 = headers[idxV1];
  } else {
    leadV1 = new Float64Array(n);
    nameV1 = 'None (zero-padded)';
    warnings.push('Single-column CSV detected; Lead V1 zero-padded.');
  }

  const validFs = Number(fs) > 0 ? Number(fs) : 100;
  return {
    leadII,
    leadV1,
    fs: validFs,
    leads_used: [headers[idxII], nameV1],
    available_leads: headers,
    duration_sec: Number((n / validFs).toFixed(2)),
    warnings,
  };
}

/**
 * Pure-JS ECG Signal Processing Engine matching backend/preprocessing.py & enhancepreprocessed.py 1:1.
 * Includes:
 * - Arbitrary-length exact FFT (Bluestein's algorithm over radix-2 FFT)
 * - Exact SciPy 4th-order Butterworth 0.5-40 Hz zero-phase SOS bandpass filter (sosfiltfilt)
 * - Exact PyWavelets Daubechies-4 (db4) level-4 DWT with symmetric boundary extension
 * - Clinical R-peak & PQRST delineation + HRV / AFIB rhythm metrics
 */

export const TARGET_FS = 100;
export const TARGET_LEN = 1000;

// Exact SciPy butter(4, [0.5, 40.0], btype='bandpass', fs=100, output='sos')
const BUTTER_BP_SOS = [
  [0.41433450842934577, 0.8286690168586915, 0.41433450842934577, 1.0, 1.042608460963056, 0.2936105865064592],
  [1.0, 2.0, 1.0, 1.0, 1.3219113054843616, 0.635000732071908],
  [1.0, -2.0, 1.0, 1.0, -1.9422241623269227, 0.9431999636237346],
  [1.0, -2.0, 1.0, 1.0, -1.9754369965573308, 0.9764151112867349],
];

// Exact PyWavelets pywt.Wavelet('db4') decomposition filters
const DB4_DEC_LO = [
  -0.010597401785069032,
  0.0328830116668852,
  0.030841381835560764,
  -0.18703481171909309,
  -0.027983769416859854,
  0.6308807679298589,
  0.7148465705529157,
  0.2303778133088965,
];

const DB4_DEC_HI = [
  -0.2303778133088965,
  0.7148465705529157,
  -0.6308807679298589,
  -0.027983769416859854,
  0.18703481171909309,
  0.030841381835560764,
  -0.0328830116668852,
  -0.010597401785069032,
];

// =============== Radix-2 + Bluestein Exact Arbitrary-Length FFT ===============

function fftRadix2(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

export function fftExact(inputRe, inputIm = null, inverse = false) {
  const n = inputRe.length;
  const isPow2 = (n & (n - 1)) === 0;
  if (isPow2) {
    const re = Float64Array.from(inputRe);
    const im = inputIm ? Float64Array.from(inputIm) : new Float64Array(n);
    fftRadix2(re, im, inverse);
    return { re, im };
  }

  // Bluestein's algorithm for arbitrary N (e.g., N = 1000)
  let m = 1;
  while (m < 2 * n - 1) m <<= 1;

  const sign = inverse ? 1 : -1;
  const cosTable = new Float64Array(n);
  const sinTable = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const angle = (sign * Math.PI * ((i * i) % (2 * n))) / n;
    cosTable[i] = Math.cos(angle);
    sinTable[i] = Math.sin(angle);
  }

  const aRe = new Float64Array(m);
  const aIm = new Float64Array(m);
  for (let i = 0; i < n; i++) {
    const xRe = inputRe[i];
    const xIm = inputIm ? inputIm[i] : 0;
    aRe[i] = xRe * cosTable[i] - xIm * sinTable[i];
    aIm[i] = xRe * sinTable[i] + xIm * cosTable[i];
  }

  const bRe = new Float64Array(m);
  const bIm = new Float64Array(m);
  bRe[0] = cosTable[0];
  bIm[0] = -sinTable[0];
  for (let i = 1; i < n; i++) {
    bRe[i] = cosTable[i];
    bIm[i] = -sinTable[i];
    bRe[m - i] = cosTable[i];
    bIm[m - i] = -sinTable[i];
  }

  fftRadix2(aRe, aIm, false);
  fftRadix2(bRe, bIm, false);

  const cRe = new Float64Array(m);
  const cIm = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    cRe[i] = aRe[i] * bRe[i] - aIm[i] * bIm[i];
    cIm[i] = aRe[i] * bIm[i] + aIm[i] * bRe[i];
  }
  fftRadix2(cRe, cIm, true);

  const outRe = new Float64Array(n);
  const outIm = new Float64Array(n);
  const scale = inverse ? 1 / n : 1;
  for (let i = 0; i < n; i++) {
    outRe[i] = (cRe[i] * cosTable[i] - cIm[i] * sinTable[i]) * scale;
    outIm[i] = (cRe[i] * sinTable[i] + cIm[i] * cosTable[i]) * scale;
  }
  return { re: outRe, im: outIm };
}

// =============== Resampling (matches scipy.signal.resample for 1D) ===============

export function resample1D(sig, originalFs, targetFs = TARGET_FS) {
  if (!originalFs || Math.abs(originalFs - targetFs) < 1e-6) {
    return Float64Array.from(sig);
  }
  const nIn = sig.length;
  const nOut = Math.max(1, Math.round((nIn * targetFs) / originalFs));
  if (nOut === nIn) return Float64Array.from(sig);

  // Fourier resampling (exact equivalent of scipy.signal.resample)
  const { re: Xre, im: Xim } = fftExact(sig, null, false);
  const Yre = new Float64Array(nOut);
  const Yim = new Float64Array(nOut);
  const nMin = Math.min(nIn, nOut);
  const half = Math.floor((nMin + 1) / 2);

  for (let i = 0; i < half; i++) {
    Yre[i] = Xre[i];
    Yim[i] = Xim[i];
  }
  const negCount = nMin - half;
  for (let i = 1; i <= negCount; i++) {
    Yre[nOut - i] = Xre[nIn - i];
    Yim[nOut - i] = Xim[nIn - i];
  }
  // Nyquist bin split when even
  if (nMin % 2 === 0) {
    const nyq = nMin / 2;
    if (nOut < nIn) {
      Yre[nyq] = Xre[nyq];
      Yim[nyq] = Xim[nyq];
    } else if (nOut > nIn) {
      Yre[nyq] = Xre[nyq] * 0.5;
      Yim[nyq] = Xim[nyq] * 0.5;
      Yre[nOut - nyq] = Xre[nyq] * 0.5;
      Yim[nOut - nyq] = Xim[nyq] * 0.5;
    }
  }

  const { re: out } = fftExact(Yre, Yim, true);
  const ratio = nOut / nIn;
  for (let i = 0; i < nOut; i++) out[i] *= ratio;
  return out;
}

// =============== Zero-Phase SOS Bandpass Filter (sosfiltfilt) ===============

function sosfilt1D(x, sos) {
  let y = Float64Array.from(x);
  for (let s = 0; s < sos.length; s++) {
    const [b0, b1, b2, , a1, a2] = sos[s];
    // Compute steady-state zi for step response matching scipy.signal.sosfilt_zi
    const sumB = b0 + b1 + b2;
    const sumA = 1 + a1 + a2;
    const scale = Math.abs(sumA) > 1e-12 ? sumB / sumA : 0;
    const z1Init = (b1 + b2 - (a1 + a2) * scale) * y[0];
    const z2Init = (b2 - a2 * scale) * y[0];

    let z1 = z1Init;
    let z2 = z2Init;
    const out = new Float64Array(y.length);
    for (let i = 0; i < y.length; i++) {
      const xi = y[i];
      const yi = b0 * xi + z1;
      z1 = b1 * xi - a1 * yi + z2;
      z2 = b2 * xi - a2 * yi;
      out[i] = yi;
    }
    y = out;
  }
  return y;
}

export function sosfiltfilt(x, sos = BUTTER_BP_SOS) {
  const n = x.length;
  const padLen = Math.min(n - 1, 3 * (2 * sos.length + 1)); // matches scipy odd padding
  const ext = new Float64Array(n + 2 * padLen);

  // Odd extension at start: 2*x[0] - x[padLen..1]
  for (let i = 0; i < padLen; i++) {
    ext[i] = 2 * x[0] - x[padLen - i];
  }
  for (let i = 0; i < n; i++) {
    ext[padLen + i] = x[i];
  }
  // Odd extension at end: 2*x[n-1] - x[n-2..n-1-padLen]
  for (let i = 0; i < padLen; i++) {
    ext[padLen + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  }

  // Forward pass
  const fwd = sosfilt1D(ext, sos);
  // Reverse
  const rev = new Float64Array(fwd.length);
  for (let i = 0; i < fwd.length; i++) rev[i] = fwd[fwd.length - 1 - i];
  // Backward pass
  const bwd = sosfilt1D(rev, sos);
  // Reverse back and strip padding
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = bwd[bwd.length - 1 - (padLen + i)];
  }
  return out;
}

// =============== Daubechies-4 (db4) Level-4 DWT (matches pywt.wavedec) ===============

function symmetricIndex(idx, n) {
  let i = idx;
  while (i < 0 || i >= n) {
    if (i < 0) i = -i - 1;
    if (i >= n) i = 2 * n - 1 - i;
  }
  return i;
}

function dwtSingleLevelDb4(signal) {
  const n = signal.length;
  const fLen = DB4_DEC_LO.length; // 8
  const outLen = Math.floor((n + fLen - 1) / 2);
  const cA = new Float64Array(outLen);
  const cD = new Float64Array(outLen);

  // Matches PyWavelets symmetric-mode downsampling (step=2, starting at offset 1)
  for (let k = 0; k < outLen; k++) {
    let sumA = 0;
    let sumD = 0;
    const base = 2 * k + 1;
    for (let j = 0; j < fLen; j++) {
      const sIdx = symmetricIndex(base - j, n);
      const val = signal[sIdx];
      sumA += DB4_DEC_LO[j] * val;
      sumD += DB4_DEC_HI[j] * val;
    }
    cA[k] = sumA;
    cD[k] = sumD;
  }
  return { cA, cD };
}

export function wavedecDb4Details(signal, level = 4) {
  let approx = Float64Array.from(signal);
  const details = [];
  for (let l = 0; l < level; l++) {
    const { cA, cD } = dwtSingleLevelDb4(approx);
    details.push(cD);
    approx = cA;
  }
  // pywt.wavedec returns [cA_n, cD_n, cD_{n-1}, ..., cD_1]
  // enhancepreprocessed.py concatenates coeffs[1:] => [cD4, cD3, cD2, cD1]
  const ordered = details.reverse();
  const totalLen = ordered.reduce((acc, arr) => acc + arr.length, 0);
  const out = new Float64Array(totalLen);
  let offset = 0;
  for (const arr of ordered) {
    out.set(arr, offset);
    offset += arr.length;
  }
  return out;
}

// =============== Helpers: Normalize & Pad/Trim ===============

function zNormalize1D(arr) {
  const n = arr.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += arr[i];
  mean /= Math.max(n, 1);

  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = arr[i] - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / Math.max(n, 1));
  const out = new Float64Array(n);
  const denom = std + 1e-10;
  for (let i = 0; i < n; i++) out[i] = (arr[i] - mean) / denom;
  return out;
}

function padOrTrim1D(arr, maxLen = TARGET_LEN) {
  const out = new Float64Array(maxLen);
  const copyLen = Math.min(arr.length, maxLen);
  for (let i = 0; i < copyLen; i++) out[i] = arr[i];
  return out;
}

// =============== Main Model Preprocessing Pipelines ===============

/**
 * Exact match to preprocess_non_fft -> interleaved Float32Array of shape (1000, 2)
 * plus separate leadII/leadV1 arrays for visualization & clinical metrics.
 */
export function preprocessNonFft(leadII, leadV1, originalFs = 100) {
  const sII = resample1D(leadII, originalFs, TARGET_FS);
  const sV1 = resample1D(leadV1, originalFs, TARGET_FS);

  const fII = padOrTrim1D(zNormalize1D(sosfiltfilt(sII, BUTTER_BP_SOS)), TARGET_LEN);
  const fV1 = padOrTrim1D(zNormalize1D(sosfiltfilt(sV1, BUTTER_BP_SOS)), TARGET_LEN);

  const tensorData = new Float32Array(TARGET_LEN * 2);
  for (let i = 0; i < TARGET_LEN; i++) {
    tensorData[i * 2] = fII[i];
    tensorData[i * 2 + 1] = fV1[i];
  }
  return { tensorData, leadII: fII, leadV1: fV1 };
}

/**
 * Exact match to preprocess_fft_enhanced -> interleaved Float32Array of shape (1000, 5):
 * [time_II, time_V1, fft_band_II, fft_band_V1, wavelet_db4_II]
 */
export function preprocessFftEnhanced(leadII, leadV1, originalFs = 100) {
  const sII = resample1D(leadII, originalFs, TARGET_FS);
  const sV1 = resample1D(leadV1, originalFs, TARGET_FS);
  const n = sII.length;

  // 1. FFT bandpower (0.5 - 20 Hz)
  const { re: reII, im: imII } = fftExact(sII);
  const { re: reV1, im: imV1 } = fftExact(sV1);

  const bandII = [];
  const bandV1 = [];
  for (let k = 0; k < n; k++) {
    const freq = k <= Math.floor((n - 1) / 2) ? (k * TARGET_FS) / n : ((k - n) * TARGET_FS) / n;
    if (freq >= 0.5 && freq <= 20.0) {
      bandII.push(Math.hypot(reII[k], imII[k]));
      bandV1.push(Math.hypot(reV1[k], imV1[k]));
    }
  }
  const fftPowII = padOrTrim1D(Float64Array.from(bandII), TARGET_LEN);
  const fftPowV1 = padOrTrim1D(Float64Array.from(bandV1), TARGET_LEN);

  // 2. Daubechies-4 Level-4 wavelet details (Lead II)
  const wavRaw = padOrTrim1D(wavedecDb4Details(sII, 4), TARGET_LEN);

  // 3. Z-score normalize each channel matching enhancepreprocessed.py
  const timeNormII = padOrTrim1D(zNormalize1D(sII), TARGET_LEN);
  const timeNormV1 = padOrTrim1D(zNormalize1D(sV1), TARGET_LEN);
  const fftNormII = zNormalize1D(fftPowII);
  const fftNormV1 = zNormalize1D(fftPowV1);
  const wavNorm = zNormalize1D(wavRaw);

  const tensorData = new Float32Array(TARGET_LEN * 5);
  for (let i = 0; i < TARGET_LEN; i++) {
    const base = i * 5;
    tensorData[base] = timeNormII[i];
    tensorData[base + 1] = timeNormV1[i];
    tensorData[base + 2] = fftNormII[i];
    tensorData[base + 3] = fftNormV1[i];
    tensorData[base + 4] = wavNorm[i];
  }

  return { tensorData, waveletDb4II: wavNorm };
}

// =============== FFT Spectrum for Interactive Chart (0 - 40 Hz) ===============

export function computeFftSpectrum(leadII, leadV1, originalFs = 100) {
  const sII = padOrTrim1D(resample1D(leadII, originalFs, TARGET_FS), TARGET_LEN);
  const sV1 = padOrTrim1D(resample1D(leadV1, originalFs, TARGET_FS), TARGET_LEN);

  // Remove DC offset
  let meanII = 0, meanV1 = 0;
  for (let i = 0; i < TARGET_LEN; i++) { meanII += sII[i]; meanV1 += sV1[i]; }
  meanII /= TARGET_LEN; meanV1 /= TARGET_LEN;
  for (let i = 0; i < TARGET_LEN; i++) { sII[i] -= meanII; sV1[i] -= meanV1; }

  const { re: reII, im: imII } = fftExact(sII);
  const { re: reV1, im: imV1 } = fftExact(sV1);

  const half = Math.floor(TARGET_LEN / 2);
  const frequencies = [];
  const lead_ii_magnitude = [];
  const lead_v1_magnitude = [];

  let domFreqII = 0, maxMagII = -1;
  let domFreqV1 = 0, maxMagV1 = -1;
  let totalCardiacEnergy = 1e-10;
  let afBandEnergy = 0;

  for (let k = 0; k <= half; k++) {
    const f = (k * TARGET_FS) / TARGET_LEN;
    if (f > 40.0 + 1e-9) break;
    const mII = Math.hypot(reII[k], imII[k]) / (TARGET_LEN / 2);
    const mV1 = Math.hypot(reV1[k], imV1[k]) / (TARGET_LEN / 2);
    frequencies.push(Number(f.toFixed(3)));
    lead_ii_magnitude.push(Number(mII.toFixed(5)));
    lead_v1_magnitude.push(Number(mV1.toFixed(5)));

    if (f >= 0.5 && f <= 20.0) {
      if (mII > maxMagII) { maxMagII = mII; domFreqII = f; }
      if (mV1 > maxMagV1) { maxMagV1 = mV1; domFreqV1 = f; }
      totalCardiacEnergy += mII * mII;
      if (f >= 4.0 && f <= 10.0) afBandEnergy += mII * mII;
    }
  }

  return {
    frequencies,
    lead_ii_magnitude,
    lead_v1_magnitude,
    dominant_freq_ii_hz: Number(domFreqII.toFixed(2)),
    dominant_freq_v1_hz: Number(domFreqV1.toFixed(2)),
    af_band_energy_ratio: Number((afBandEnergy / totalCardiacEnergy).toFixed(4)),
  };
}

// =============== Clinical R-Peak / PQRST Delineator & HRV Telemetry ===============

function analyzeLeadClinical(sig, fs = TARGET_FS) {
  const n = sig.length;
  if (n < 50) {
    return {
      pqrst_marks: { p_peaks: [], q_peaks: [], r_peaks: [], s_peaks: [], t_peaks: [] },
      heart_rate_bpm: 0, mean_rr_ms: 0, sdnn_ms: 0, rmssd_ms: 0, pnn50_pct: 0,
      rr_cv: 0, r_peak_count: 0, p_peak_count: 0, p_wave_ratio: 0,
      irregular_rr: false, p_waves_diminished: false,
    };
  }

  // Compute squared derivative + moving window energy (Pan-Tompkins inspired)
  const diff = new Float64Array(n);
  for (let i = 1; i < n - 1; i++) {
    const d = (sig[i + 1] - sig[i - 1]) * 0.5;
    diff[i] = d * d;
  }
  const win = Math.max(3, Math.round(0.12 * fs)); // 120ms integration window
  const mwi = new Float64Array(n);
  let runSum = 0;
  for (let i = 0; i < n; i++) {
    runSum += diff[i];
    if (i >= win) runSum -= diff[i - win];
    mwi[i] = runSum / win;
  }

  // Adaptive threshold
  let mwiMean = 0, mwiMax = 0;
  for (let i = 0; i < n; i++) {
    mwiMean += mwi[i];
    if (mwi[i] > mwiMax) mwiMax = mwi[i];
  }
  mwiMean /= n;
  const thresh = mwiMean + 0.22 * (mwiMax - mwiMean);

  const minDist = Math.round(0.28 * fs); // 280ms refractory period (~214 BPM max)
  const rPeaks = [];
  let i = 2;
  while (i < n - 2) {
    if (mwi[i] > thresh) {
      // Find end of burst above threshold
      let end = i;
      while (end < n - 1 && mwi[end] > thresh * 0.5) end++;
      // Refine to sharpest absolute peak in original ECG around [i - 6, end + 4]
      const lo = Math.max(1, i - Math.round(0.08 * fs));
      const hi = Math.min(n - 2, end + Math.round(0.04 * fs));
      let bestIdx = lo;
      let bestAbs = -1;
      for (let k = lo; k <= hi; k++) {
        const a = Math.abs(sig[k]);
        if (a > bestAbs) { bestAbs = a; bestIdx = k; }
      }
      if (rPeaks.length === 0 || bestIdx - rPeaks[rPeaks.length - 1] >= minDist) {
        rPeaks.push(bestIdx);
      } else if (Math.abs(sig[bestIdx]) > Math.abs(sig[rPeaks[rPeaks.length - 1]])) {
        rPeaks[rPeaks.length - 1] = bestIdx;
      }
      i = end + 1;
    } else {
      i++;
    }
  }

  // Local Q, S, P, T wave delineation around each R peak
  const pPeaks = [];
  const qPeaks = [];
  const sPeaks = [];
  const tPeaks = [];

  for (const r of rPeaks) {
    const rPol = sig[r] >= 0 ? 1 : -1;

    // Q: local extremum opposite to R in [r - 8, r - 1] (80ms before R)
    let qIdx = -1, qVal = Infinity;
    for (let k = Math.max(0, r - 8); k < r; k++) {
      const v = sig[k] * rPol;
      if (v < qVal) { qVal = v; qIdx = k; }
    }
    if (qIdx >= 0) qPeaks.push(qIdx);

    // S: local extremum opposite to R in [r + 1, r + 9] (90ms after R)
    let sIdx = -1, sVal = Infinity;
    for (let k = r + 1; k <= Math.min(n - 1, r + 9); k++) {
      const v = sig[k] * rPol;
      if (v < sVal) { sVal = v; sIdx = k; }
    }
    if (sIdx >= 0) sPeaks.push(sIdx);

    // P: prominent local positive peak in [r - 24, r - 8] (80-240ms before R)
    const pLo = Math.max(1, r - 24);
    const pHi = Math.max(pLo, r - 8);
    let pIdx = -1, pVal = -Infinity;
    for (let k = pLo; k < pHi; k++) {
      if (sig[k] > sig[k - 1] && sig[k] >= sig[k + 1] && sig[k] > pVal) {
        pVal = sig[k];
        pIdx = k;
      }
    }
    // Require P wave to stand noticeably above baseline noise
    if (pIdx >= 0 && pVal > 0.12) pPeaks.push(pIdx);

    // T: prominent local peak in [r + 14, r + 42] (140-420ms after R)
    const tLo = Math.min(n - 2, r + 14);
    const tHi = Math.min(n - 2, r + 42);
    let tIdx = -1, tVal = -Infinity;
    for (let k = tLo; k <= tHi; k++) {
      const v = Math.abs(sig[k]);
      if (v > tVal) { tVal = v; tIdx = k; }
    }
    if (tIdx >= 0 && tVal > 0.15) tPeaks.push(tIdx);
  }

  let meanRrMs = 0, hrBpm = 0, sdnnMs = 0, rmssdMs = 0, pnn50 = 0, cvRr = 0;
  if (rPeaks.length > 1) {
    const rrMs = [];
    for (let k = 1; k < rPeaks.length; k++) {
      rrMs.push(((rPeaks[k] - rPeaks[k - 1]) / fs) * 1000.0);
    }
    meanRrMs = rrMs.reduce((a, b) => a + b, 0) / rrMs.length;
    hrBpm = meanRrMs > 0 ? 60000.0 / meanRrMs : 0;
    const varRr = rrMs.reduce((a, v) => a + (v - meanRrMs) ** 2, 0) / rrMs.length;
    sdnnMs = Math.sqrt(varRr);
    cvRr = meanRrMs > 0 ? sdnnMs / meanRrMs : 0;

    if (rrMs.length > 1) {
      let sqDiff = 0;
      let over50 = 0;
      for (let k = 1; k < rrMs.length; k++) {
        const d = Math.abs(rrMs[k] - rrMs[k - 1]);
        sqDiff += d * d;
        if (d > 50) over50++;
      }
      rmssdMs = Math.sqrt(sqDiff / (rrMs.length - 1));
      pnn50 = (over50 / (rrMs.length - 1)) * 100.0;
    }
  }

  const pRatio = rPeaks.length > 0 ? pPeaks.length / rPeaks.length : 0;
  return {
    pqrst_marks: {
      p_peaks: pPeaks,
      q_peaks: qPeaks,
      r_peaks: rPeaks,
      s_peaks: sPeaks,
      t_peaks: tPeaks,
    },
    heart_rate_bpm: Number(hrBpm.toFixed(1)),
    mean_rr_ms: Number(meanRrMs.toFixed(1)),
    sdnn_ms: Number(sdnnMs.toFixed(1)),
    rmssd_ms: Number(rmssdMs.toFixed(1)),
    pnn50_pct: Number(pnn50.toFixed(1)),
    rr_cv: Number(cvRr.toFixed(3)),
    r_peak_count: rPeaks.length,
    p_peak_count: pPeaks.length,
    p_wave_ratio: Number(pRatio.toFixed(2)),
    irregular_rr: sdnnMs > 80.0 || cvRr > 0.12,
    p_waves_diminished: pRatio < 0.5,
  };
}

export function extractClinicalFeatures(leadII, leadV1, fs = TARGET_FS) {
  return {
    lead_ii: analyzeLeadClinical(leadII, fs),
    lead_v1: analyzeLeadClinical(leadV1, fs),
  };
}

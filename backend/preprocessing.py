import io
import os
import shutil
import tempfile
import numpy as np
import pandas as pd
import pywt
import wfdb
from scipy.signal import butter, sosfiltfilt, resample
import neurokit2 as nk

TARGET_FS = 100
TARGET_LEN = 1000


def resample_to_target(signal: np.ndarray, original_fs: float, target_fs: float = TARGET_FS) -> np.ndarray:
    if original_fs is None or original_fs <= 0 or abs(original_fs - target_fs) < 1e-6:
        return signal.astype(np.float64)
    num_samples = max(1, int(round(len(signal) * target_fs / original_fs)))
    return resample(signal, num_samples, axis=0)


def _pad_or_trim_2d(arr: np.ndarray, max_len: int = TARGET_LEN) -> np.ndarray:
    if len(arr) >= max_len:
        return arr[:max_len]
    pad_len = max_len - len(arr)
    return np.pad(arr, ((0, pad_len), (0, 0)), mode="constant")


def _pad_or_trim_1d(arr: np.ndarray, max_len: int = TARGET_LEN) -> np.ndarray:
    if len(arr) >= max_len:
        return arr[:max_len]
    return np.pad(arr, (0, max_len - len(arr)), mode="constant")


def preprocess_non_fft(
    signal: np.ndarray,
    original_fs: float = 100,
    target_fs: float = TARGET_FS,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    max_len: int = TARGET_LEN,
) -> np.ndarray:
    """Exact match to enhancepreprocessed.py -> shape (1000, 2)."""
    sig = resample_to_target(signal, original_fs, target_fs)
    nyq = 0.5 * target_fs
    hi = min(highcut, nyq - 1.0)
    sos = butter(4, [lowcut, hi], btype="bandpass", fs=target_fs, output="sos")
    filtered = sosfiltfilt(sos, sig, axis=0)
    filtered = (filtered - np.mean(filtered, axis=0)) / (np.std(filtered, axis=0) + 1e-10)
    filtered = _pad_or_trim_2d(filtered, max_len)
    return filtered.astype(np.float32)


def preprocess_fft_enhanced(
    signal: np.ndarray,
    original_fs: float = 100,
    target_fs: float = TARGET_FS,
    max_len: int = TARGET_LEN,
) -> np.ndarray:
    """Exact match to enhancepreprocessed.py -> shape (1000, 5):
    [time_II, time_V1, fft_band_II, fft_band_V1, wavelet_db4_II].
    """
    sig = resample_to_target(signal, original_fs, target_fs)

    # 1. FFT bandpower features (0.5 - 20 Hz)
    fft_vals = np.fft.fft(sig, axis=0)
    freqs = np.fft.fftfreq(len(sig), 1.0 / target_fs)
    band_mask = (freqs >= 0.5) & (freqs <= 20.0)
    fft_power = np.abs(fft_vals[band_mask])
    fft_power = _pad_or_trim_2d(fft_power, max_len)

    # 2. Wavelet decomposition (Lead II, db4 level 4)
    coeffs = pywt.wavedec(sig[:, 0], "db4", level=4)
    wavelet_feats = np.concatenate(coeffs[1:], axis=0)
    wavelet_feats = _pad_or_trim_1d(wavelet_feats, max_len).reshape(-1, 1)

    # 3. Z-score normalize each group
    def norm(x: np.ndarray) -> np.ndarray:
        return (x - np.mean(x, axis=0)) / (np.std(x, axis=0) + 1e-10)

    time_norm = _pad_or_trim_2d(norm(sig), max_len)
    fft_norm = _pad_or_trim_2d(norm(fft_power), max_len)
    wavelet_norm = _pad_or_trim_2d(norm(wavelet_feats), max_len)

    features = np.stack(
        [
            time_norm[:, 0],
            time_norm[:, 1],
            fft_norm[:, 0],
            fft_norm[:, 1],
            wavelet_norm[:, 0],
        ],
        axis=1,
    )
    return features.astype(np.float32)


def compute_fft_spectrum(signal: np.ndarray, original_fs: float = 100) -> dict:
    """Returns positive frequency spectrum (0 - 40 Hz) for Lead II and Lead V1."""
    sig = resample_to_target(signal, original_fs, TARGET_FS)
    sig = _pad_or_trim_2d(sig, TARGET_LEN)
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / TARGET_FS)
    mag_ii = np.abs(np.fft.rfft(sig[:, 0] - np.mean(sig[:, 0]))) / (n / 2.0)
    mag_v1 = np.abs(np.fft.rfft(sig[:, 1] - np.mean(sig[:, 1]))) / (n / 2.0)

    mask = (freqs >= 0.0) & (freqs <= 40.0)
    f_sel = freqs[mask]
    m_ii = mag_ii[mask]
    m_v1 = mag_v1[mask]

    # Dominant frequency in atrial/cardiac band (0.5 - 20 Hz)
    cardiac_mask = (f_sel >= 0.5) & (f_sel <= 20.0)
    dom_freq_ii = float(f_sel[cardiac_mask][np.argmax(m_ii[cardiac_mask])]) if np.any(cardiac_mask) else 0.0
    dom_freq_v1 = float(f_sel[cardiac_mask][np.argmax(m_v1[cardiac_mask])]) if np.any(cardiac_mask) else 0.0

    # Atrial fibrillation / flutter band energy ratio (4-10 Hz vs 0.5-20 Hz)
    af_band = (f_sel >= 4.0) & (f_sel <= 10.0)
    total_energy = float(np.sum(m_ii[cardiac_mask] ** 2)) + 1e-10
    af_band_ratio = float(np.sum(m_ii[af_band] ** 2) / total_energy)

    return {
        "frequencies": [round(float(x), 3) for x in f_sel],
        "lead_ii_magnitude": [round(float(x), 5) for x in m_ii],
        "lead_v1_magnitude": [round(float(x), 5) for x in m_v1],
        "dominant_freq_ii_hz": round(dom_freq_ii, 2),
        "dominant_freq_v1_hz": round(dom_freq_v1, 2),
        "af_band_energy_ratio": round(af_band_ratio, 4),
    }


def _clean_peaks(arr, min_dist: int = 8) -> list:
    if arr is None:
        return []
    cleaned = sorted({int(x) for x in arr if x is not None and not np.isnan(x) and 0 <= int(x) < TARGET_LEN})
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for p in cleaned[1:]:
        if p - merged[-1] >= min_dist:
            merged.append(p)
    return merged


def extract_clinical_features(lead_ii: np.ndarray, lead_v1: np.ndarray, fs: int = TARGET_FS) -> dict:
    """Runs NeuroKit2 PQRST delineation and computes HRV / AFIB rhythm metrics."""
    def analyze_lead(sig: np.ndarray, method: str = "neurokit"):
        try:
            _, info = nk.ecg_process(sig, sampling_rate=fs, method=method)
            marks = {
                "p_peaks": _clean_peaks(info.get("ECG_P_Peaks", [])),
                "q_peaks": _clean_peaks(info.get("ECG_Q_Peaks", [])),
                "r_peaks": _clean_peaks(info.get("ECG_R_Peaks", [])),
                "s_peaks": _clean_peaks(info.get("ECG_S_Peaks", [])),
                "t_peaks": _clean_peaks(info.get("ECG_T_Peaks", [])),
            }
            r_peaks = marks["r_peaks"]
            if len(r_peaks) > 1:
                rr_sec = np.diff(r_peaks) / float(fs)
                rr_ms = rr_sec * 1000.0
                mean_rr_ms = float(np.mean(rr_ms))
                hr_bpm = float(60000.0 / mean_rr_ms) if mean_rr_ms > 0 else 0.0
                sdnn_ms = float(np.std(rr_ms))
                rr_diff = np.diff(rr_ms)
                rmssd_ms = float(np.sqrt(np.mean(rr_diff ** 2))) if len(rr_diff) > 0 else 0.0
                pnn50 = float(np.mean(np.abs(rr_diff) > 50.0) * 100.0) if len(rr_diff) > 0 else 0.0
                cv_rr = float(sdnn_ms / mean_rr_ms) if mean_rr_ms > 0 else 0.0
            else:
                mean_rr_ms = hr_bpm = sdnn_ms = rmssd_ms = pnn50 = cv_rr = 0.0

            p_ratio = float(len(marks["p_peaks"]) / max(len(r_peaks), 1)) if r_peaks else 0.0
            return {
                "pqrst_marks": marks,
                "heart_rate_bpm": round(hr_bpm, 1),
                "mean_rr_ms": round(mean_rr_ms, 1),
                "sdnn_ms": round(sdnn_ms, 1),
                "rmssd_ms": round(rmssd_ms, 1),
                "pnn50_pct": round(pnn50, 1),
                "rr_cv": round(cv_rr, 3),
                "r_peak_count": len(r_peaks),
                "p_peak_count": len(marks["p_peaks"]),
                "p_wave_ratio": round(p_ratio, 2),
                "irregular_rr": bool(sdnn_ms > 80.0 or cv_rr > 0.12),
                "p_waves_diminished": bool(p_ratio < 0.5),
            }
        except Exception as exc:
            return {
                "pqrst_marks": {"p_peaks": [], "q_peaks": [], "r_peaks": [], "s_peaks": [], "t_peaks": []},
                "heart_rate_bpm": 0.0,
                "mean_rr_ms": 0.0,
                "sdnn_ms": 0.0,
                "rmssd_ms": 0.0,
                "pnn50_pct": 0.0,
                "rr_cv": 0.0,
                "r_peak_count": 0,
                "p_peak_count": 0,
                "p_wave_ratio": 0.0,
                "irregular_rr": False,
                "p_waves_diminished": False,
                "error": str(exc),
            }

    lead_ii_info = analyze_lead(lead_ii, method="neurokit")
    lead_v1_info = analyze_lead(lead_v1, method="pantompkins")
    return {"lead_ii": lead_ii_info, "lead_v1": lead_v1_info}


def load_ecg_from_wfdb(record_base_path: str, start_sec: float = 0.0, max_duration_sec: float = 10.0) -> dict:
    """Loads a WFDB record (.dat + .hea) and extracts Lead II (or MLII) and Lead V1.
    Automatically reconciles renamed PTB-XL .dat/.hea files whose internal header
    references a zero-padded filename (e.g., 01122_lr.dat inside 1122_lr.hea),
    and slices long recordings (e.g., 30-min MIT-BIH) to a 10-second window.
    """
    hea_path = f"{record_base_path}.hea"
    dat_path = f"{record_base_path}.dat"

    def _read_window(base_path: str):
        hdr = wfdb.rdheader(base_path)
        fs = float(hdr.fs)
        total_len = int(hdr.sig_len)
        sampfrom = max(0, int(round(start_sec * fs)))
        if sampfrom >= total_len:
            sampfrom = 0
        sampto = min(total_len, sampfrom + int(round(max_duration_sec * fs)))
        return wfdb.rdrecord(base_path, sampfrom=sampfrom, sampto=sampto), total_len

    try:
        record, total_samples = _read_window(record_base_path)
    except FileNotFoundError:
        if not (os.path.exists(hea_path) and os.path.exists(dat_path)):
            raise
        with open(hea_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.read().splitlines()
        if not lines:
            raise
        internal_rec = lines[0].strip().split()[0].split("/")[0]
        ref_dat = f"{internal_rec}.dat"
        for line in lines[1:]:
            parts = line.strip().split()
            if parts and parts[0].endswith(".dat"):
                ref_dat = os.path.basename(parts[0])
                break
        with tempfile.TemporaryDirectory() as tmpdir:
            shutil.copyfile(hea_path, os.path.join(tmpdir, f"{internal_rec}.hea"))
            shutil.copyfile(dat_path, os.path.join(tmpdir, ref_dat))
            record, total_samples = _read_window(os.path.join(tmpdir, internal_rec))

    sig_names = list(record.sig_name)
    warnings = []

    if "II" in sig_names:
        idx_ii = sig_names.index("II")
        name_ii = "II"
    elif "MLII" in sig_names:
        idx_ii = sig_names.index("MLII")
        name_ii = "MLII"
    else:
        idx_ii = 0
        name_ii = sig_names[0]
        warnings.append(f"Lead II not found; using '{name_ii}' as primary channel.")

    if "V1" in sig_names:
        idx_v1 = sig_names.index("V1")
        name_v1 = "V1"
    elif record.p_signal.shape[1] > 1:
        idx_v1 = 1 if idx_ii != 1 else 0
        name_v1 = sig_names[idx_v1]
        warnings.append(f"Lead V1 not found; using '{name_v1}' as secondary channel.")
    else:
        idx_v1 = None
        name_v1 = "None (zero-padded)"
        warnings.append("Single-lead record detected; Lead V1 zero-padded.")

    if total_samples > len(record.p_signal):
        warnings.append(
            f"Long recording ({round(total_samples / float(record.fs), 1)}s) sliced to 10.0s window starting at {start_sec:.1f}s."
        )

    lead_ii = np.nan_to_num(record.p_signal[:, idx_ii], nan=0.0)
    lead_v1 = np.nan_to_num(record.p_signal[:, idx_v1], nan=0.0) if idx_v1 is not None else np.zeros_like(lead_ii)
    signal = np.stack([lead_ii, lead_v1], axis=1)

    return {
        "signal": signal,
        "fs": float(record.fs),
        "leads_used": [name_ii, name_v1],
        "available_leads": sig_names,
        "duration_sec": round(len(signal) / float(record.fs), 2),
        "warnings": warnings,
    }


def load_ecg_from_csv(raw_bytes: bytes, fs: float = 100.0) -> dict:
    """Loads a 1-column or multi-column CSV ECG file."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    warnings = []
    try:
        df = pd.read_csv(io.StringIO(text))
        # Check if first row was actually numeric (no header)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) == 0:
            df = pd.read_csv(io.StringIO(text), header=None)
            df = df.apply(pd.to_numeric, errors="coerce").dropna()
            numeric_cols = df.columns.tolist()
    except Exception:
        df = pd.read_csv(io.StringIO(text), header=None)
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        numeric_cols = df.columns.tolist()

    if len(numeric_cols) == 0 or len(df) < 50:
        raise ValueError("CSV must contain at least 50 numeric ECG samples.")

    lower_map = {str(c).strip().lower(): c for c in numeric_cols}
    col_ii = lower_map.get("ii") or lower_map.get("lead_ii") or lower_map.get("lead ii")
    col_v1 = lower_map.get("v1") or lower_map.get("lead_v1") or lower_map.get("lead v1")

    # Skip index/time columns if guessing
    filtered_cols = [c for c in numeric_cols if str(c).strip().lower() not in ("time", "t", "index", "sample", "timestamp", "unnamed: 0")]
    if not filtered_cols:
        filtered_cols = numeric_cols

    if col_ii is None:
        col_ii = filtered_cols[0]
    if col_v1 is None:
        if len(filtered_cols) > 1:
            col_v1 = filtered_cols[1] if filtered_cols[1] != col_ii else filtered_cols[0]
        else:
            col_v1 = None
            warnings.append("Single-column CSV detected; Lead V1 zero-padded.")

    lead_ii = np.nan_to_num(df[col_ii].to_numpy(dtype=np.float64), nan=0.0)
    lead_v1 = np.nan_to_num(df[col_v1].to_numpy(dtype=np.float64), nan=0.0) if col_v1 is not None else np.zeros_like(lead_ii)
    signal = np.stack([lead_ii, lead_v1], axis=1)

    return {
        "signal": signal,
        "fs": float(fs),
        "leads_used": [str(col_ii), str(col_v1) if col_v1 is not None else "None (zero-padded)"],
        "available_leads": [str(c) for c in numeric_cols],
        "duration_sec": round(len(signal) / float(fs), 2),
        "warnings": warnings,
    }

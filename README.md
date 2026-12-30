# CardioPulse AFIB — ECG Arrhythmia Diagnostic Workbench

**100% Client-Side Deep Learning ECG Arrhythmia Classifier** powered by **ONNX Runtime Web (WASM)** — deployable directly to **Cloudflare Pages** (zero backend, zero cold starts, zero server costs).

> **Thesis:** *Comparative Analysis of CNN-LSTM and ResNet-Attentive Models in ECG-Based Atrial Fibrillation Classification through Fast Fourier Transform*
> **Authors:** Christian Ivan C. Blanca, Jose Daniel Karl Castillejos, Kent Bryan N. Ode
> **Institution:** University of Cabuyao (Pamantasan ng Cabuyao), College of Computing Studies — December 2025
> **Full Manuscript (PDF, 237 pp.):** [Download from GitHub Release v1.0.0](https://github.com/Ivanblancs/cardiopulse-afib/releases/tag/v1.0.0)

---

## Features

- **4 Trained `EnhancedModelsV2` Checkpoints Running in Browser (ONNX Runtime Web):**
  - `cnn_lstm_fftv2.onnx` (5-channel: Lead II + V1 time-domain, 0.5–20 Hz FFT bandpower, `db4` level-4 wavelet — **98.31% acc / 99.41% AUC**)
  - `cnn_lstm_no_fftv2.onnx` (2-channel: Lead II + V1 0.5–40 Hz bandpass — **97.91% acc / 98.86% AUC**)
  - `resnet_attentive_fftv2.onnx` (5-channel + live temporal attention heatmap — **98.42% acc / 99.36% AUC**)
  - `resnet_attentive_no_fftv2.onnx` (2-channel + live temporal attention heatmap — **98.42% acc / 99.75% AUC**)
- **100% Exact Browser DSP Port:** Pure-JS WFDB (`.dat` + `.hea`, formats 16/61/212/80) & `.csv` parsers, SciPy-matched 4th-order Butterworth `sosfiltfilt`, Bluestein exact FFT, and PyWavelets-matched Daubechies-4 (`db4`) level-4 DWT (`0.00000` max error vs Python across all 12 PTB-XL samples).
- **12 Built-in PTB-XL Sample Records** (4 Normal, 4 AFIB, 4 AFLT) with one-click Quick-Load, raw `.hea` / `.dat` hex inspector, and client-side `.zip` downloads.
- **Interactive Dual-Lead ECG Monitor:** Lead II & V1 on a 100 Hz grid, `1x`/`2x`/`4x` zoom & pan, PQRST peak markers, HRV telemetry, and ResNet-Attentive temporal attention overlay.
- **9-Step Interactive Spotlight Page Tour**, **Thesis Benchmarks (50-epoch curves & per-class reports)**, and **Cited Open-Access ECG Data Sources** (PhysioNet PTB-XL, MIT-BIH, AFDB, NSRDB, PTB).

---

## Deploy to Cloudflare Pages (Free)

1. Go to **Cloudflare Dashboard → Workers & Pages → Create → Pages → Connect to Git**.
2. Select **`Ivanblancs/cardiopulse-afib`**.
3. Use these build settings:
   - **Framework preset:** `Vite`
   - **Root directory:** `frontend`
   - **Build command:** `npm run build`
   - **Build output directory:** `dist`
4. Click **Save and Deploy** — live in ~60 seconds with unlimited free bandwidth and zero cold starts!

## Local Development

```bash
cd frontend
npm install
npm run dev
```

*(The original Python Flask + PyTorch reference backend is preserved in `backend/` for reproducibility.)*

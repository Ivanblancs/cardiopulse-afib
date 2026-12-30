import React, { useState } from 'react';
import { Radio, Waves } from 'lucide-react';

export default function SpectrumChart({ spectrum, wavelet }) {
  const [tab, setTab] = useState('fft'); // 'fft' | 'wavelet'

  if (!spectrum) return null;

  const freqs = spectrum.frequencies || [];
  const magII = spectrum.lead_ii_magnitude || [];
  const magV1 = spectrum.lead_v1_magnitude || [];

  const W = 560;
  const H = 195;
  const padL = 38;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const renderFFT = () => {
    const maxMag = Math.max(0.01, ...magII, ...magV1);
    const maxF = 40;
    const toX = (f) => padL + (f / maxF) * plotW;
    const toY = (m) => padT + (1 - m / maxMag) * plotH;

    const ptsII = freqs.map((f, i) => `${toX(f).toFixed(1)},${toY(magII[i]).toFixed(1)}`).join(' ');
    const ptsV1 = freqs.map((f, i) => `${toX(f).toFixed(1)},${toY(magV1[i]).toFixed(1)}`).join(' ');
    const areaII = `${toX(freqs[0] || 0).toFixed(1)},${(padT + plotH).toFixed(1)} ${ptsII} ${toX(
      freqs[freqs.length - 1] || 40
    ).toFixed(1)},${(padT + plotH).toFixed(1)}`;

    return (
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
        {/* 0.5-20 Hz Model Feature Band */}
        <rect
          x={toX(0.5)}
          y={padT}
          width={toX(20) - toX(0.5)}
          height={plotH}
          fill="#0ea5e9"
          fillOpacity="0.06"
        />
        {/* 4-10 Hz Atrial Fibrillatory / Flutter Band */}
        <rect
          x={toX(4)}
          y={padT}
          width={toX(10) - toX(4)}
          height={plotH}
          fill="#f43f5e"
          fillOpacity="0.10"
        />
        <text
          x={toX(7)}
          y={padT + 11}
          textAnchor="middle"
          fill="#e11d48"
          fontSize="8.5"
          fontWeight="600"
          fontFamily="JetBrains Mono, monospace"
        >
          AF/AFLT (4–10 Hz)
        </text>
        <text
          x={toX(19.6)}
          y={padT + 11}
          textAnchor="end"
          fill="#0284c7"
          fontSize="8.5"
          fontWeight="600"
          fontFamily="JetBrains Mono, monospace"
        >
          FFT Band (0.5–20 Hz)
        </text>

        {/* Grid */}
        {[0, 5, 10, 15, 20, 25, 30, 35, 40].map((f) => (
          <g key={f}>
            <line x1={toX(f)} x2={toX(f)} y1={padT} y2={padT + plotH} stroke="#e2e8f0" strokeWidth="1" />
            <text
              x={toX(f)}
              y={H - 8}
              textAnchor="middle"
              fill="#64748b"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {f}Hz
            </text>
          </g>
        ))}

        <polygon points={areaII} fill="#10b981" fillOpacity="0.14" />
        <polyline fill="none" stroke="#38bdf8" strokeWidth="1.3" strokeOpacity="0.85" points={ptsV1} />
        <polyline fill="none" stroke="#059669" strokeWidth="1.7" points={ptsII} />
      </svg>
    );
  };

  const renderWavelet = () => {
    const arr = wavelet || [];
    if (!arr.length) return null;
    const minV = Math.min(...arr);
    const maxV = Math.max(...arr);
    const range = Math.max(maxV - minV, 1e-3);
    const toX = (i) => padL + (i / Math.max(arr.length - 1, 1)) * plotW;
    const toY = (v) => padT + (1 - (v - minV) / range) * plotH;
    // Downsample slightly for sharp SVG rendering
    const step = 2;
    const pts = [];
    for (let i = 0; i < arr.length; i += step) {
      pts.push(`${toX(i).toFixed(1)},${toY(arr[i]).toFixed(1)}`);
    }

    return (
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
        {[0, 250, 500, 750, 1000].map((idx) => (
          <g key={idx}>
            <line x1={toX(idx)} x2={toX(idx)} y1={padT} y2={padT + plotH} stroke="#e2e8f0" strokeWidth="1" />
            <text
              x={toX(idx)}
              y={H - 8}
              textAnchor="middle"
              fill="#64748b"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {idx}
            </text>
          </g>
        ))}
        <line
          x1={padL}
          x2={padL + plotW}
          y1={toY(0)}
          y2={toY(0)}
          stroke="#cbd5e1"
          strokeDasharray="3 3"
        />
        <polyline fill="none" stroke="#7c3aed" strokeWidth="1.25" points={pts.join(' ')} />
      </svg>
    );
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
            {tab === 'fft' ? (
              <Radio className="w-4 h-4 text-sky-600" />
            ) : (
              <Waves className="w-4 h-4 text-violet-600" />
            )}
            {tab === 'fft' ? 'FFT Frequency Spectrum (0–40 Hz)' : 'Daubechies-4 (db4) Wavelet Detail Features'}
          </h3>
          <p className="text-xs text-slate-500">
            {tab === 'fft'
              ? 'Input channels 3 & 4 for FFTv2 models — highlights atrial 4–10 Hz oscillation band'
              : 'Input channel 5 for FFTv2 models — level-4 DWT multi-resolution coefficients (Lead II)'}
          </p>
        </div>

        <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-semibold">
          <button
            onClick={() => setTab('fft')}
            className={`px-2.5 py-1 rounded-md transition ${
              tab === 'fft' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-700'
            }`}
          >
            FFT Spectrum
          </button>
          <button
            onClick={() => setTab('wavelet')}
            className={`px-2.5 py-1 rounded-md transition ${
              tab === 'wavelet' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500 hover:text-slate-700'
            }`}
          >
            db4 Wavelet
          </button>
        </div>
      </div>

      {tab === 'fft' ? renderFFT() : renderWavelet()}

      <div className="mt-2 pt-2.5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-3">
          {tab === 'fft' ? (
            <>
              <span className="inline-flex items-center gap-1.5 text-slate-600">
                <span className="w-2.5 h-0.5 bg-emerald-600 rounded" /> Lead II
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-600">
                <span className="w-2.5 h-0.5 bg-sky-400 rounded" /> Lead V1
              </span>
            </>
          ) : (
            <span className="inline-flex items-center gap-1.5 text-slate-600">
              <span className="w-2.5 h-0.5 bg-violet-600 rounded" /> D1–D4 Concatenated Coeffs
            </span>
          )}
        </div>
        <div className="flex items-center gap-4 font-mono text-[11px] text-slate-600 tabular-nums">
          <span>
            Dom Freq II: <strong className="text-slate-900">{spectrum.dominant_freq_ii_hz} Hz</strong>
          </span>
          <span>
            4–10 Hz Energy: <strong className="text-rose-600">{(spectrum.af_band_energy_ratio * 100).toFixed(1)}%</strong>
          </span>
        </div>
      </div>
    </div>
  );
}

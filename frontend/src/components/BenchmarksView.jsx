import React, { useState } from 'react';
import { Award, BarChart3, Clock, Download, ExternalLink, FileText, Layers, TrendingUp } from 'lucide-react';
import { THESIS_PDF_URL, THESIS_RELEASE_URL } from '../constants';

const CURVE_COLORS = {
  cnn_lstm_fftv2: '#059669',
  cnn_lstm_no_fftv2: '#6ee7b7',
  resnet_attentive_fftv2: '#0284c7',
  resnet_attentive_no_fftv2: '#7c3aed',
};

export default function BenchmarksView({ benchmarks = [] }) {
  const [curveMetric, setCurveMetric] = useState('val_acc'); // 'val_acc' | 'val_loss' | 'train_loss'

  if (!benchmarks.length) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
        Loading thesis evaluation benchmarks...
      </div>
    );
  }

  const bestAcc = Math.max(...benchmarks.map((b) => b.metrics?.accuracy || 0));
  const bestAuc = Math.max(...benchmarks.map((b) => b.metrics?.auc_weighted || 0));

  // Build SVG 50-epoch curve plot
  const W = 820;
  const H = 260;
  const padL = 48;
  const padR = 20;
  const padT = 18;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allVals = benchmarks.flatMap((b) => (b.curves || []).map((c) => c[curveMetric]));
  const rawMin = allVals.length ? Math.min(...allVals) : 0;
  const rawMax = allVals.length ? Math.max(...allVals) : 1;
  const yMin = curveMetric === 'val_acc' ? Math.max(0, Math.floor(rawMin * 10) / 10) : 0;
  const yMax = curveMetric === 'val_acc' ? 1.0 : Math.ceil(rawMax * 10) / 10;
  const yRange = Math.max(yMax - yMin, 0.05);

  const toX = (epoch) => padL + ((epoch - 1) / 49) * plotW;
  const toY = (v) => padT + (1 - (v - yMin) / yRange) * plotH;

  return (
    <div className="space-y-6">
      {/* Thesis Manuscript Card */}
      <div className="rounded-xl border border-emerald-200 bg-gradient-to-r from-emerald-50/80 via-white to-sky-50/70 p-5 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1 max-w-2xl">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-emerald-700">
            <FileText className="w-3.5 h-3.5" />
            Published Thesis Manuscript · December 2025 · 237 Pages
          </div>
          <h3 className="text-sm sm:text-base font-extrabold text-slate-900 leading-snug">
            Comparative Analysis of CNN-LSTM and ResNet-Attentive Models in ECG-Based Atrial Fibrillation Classification through Fast Fourier Transform
          </h3>
          <p className="text-xs text-slate-600">
            <strong>Authors:</strong> Christian Ivan C. Blanca, Jose Daniel Karl Castillejos, Kent Bryan N. Ode ·{' '}
            <span className="text-slate-500">University of Cabuyao (Pamantasan ng Cabuyao), College of Computing Studies</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <a
            href={THESIS_RELEASE_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition shadow-sm"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            View Thesis Release
          </a>
          <a
            href={THESIS_PDF_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 text-xs font-semibold transition"
          >
            <Download className="w-3.5 h-3.5 text-emerald-600" />
            Download PDF (40.7 MB)
          </a>
        </div>
      </div>

      {/* Header Summary Banner */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-sky-700 bg-sky-50 border border-sky-200 px-2.5 py-0.5 rounded-full mb-2">
            <Award className="w-3.5 h-3.5" />
            PTB-XL Thesis Evaluation · EnhancedModelsV2 (Nov 2025)
          </div>
          <h2 className="text-xl font-extrabold text-slate-900">
            Comparative Model Performance &amp; 50-Epoch Learning Curves
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Direct evaluation exports from your 4 trained PyTorch models on the 1,771-record PTB-XL stratified test split (Normal, AFIB, AFLT).
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="rounded-lg bg-slate-50 border border-slate-200 px-4 py-2.5 text-right">
            <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">Peak Test Accuracy</div>
            <div className="text-xl font-extrabold font-mono text-emerald-600 tabular-nums">
              {(bestAcc * 100).toFixed(2)}%
            </div>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 px-4 py-2.5 text-right">
            <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">Peak Weighted AUC</div>
            <div className="text-xl font-extrabold font-mono text-sky-600 tabular-nums">
              {(bestAuc * 100).toFixed(2)}%
            </div>
          </div>
        </div>
      </div>

      {/* Main Comparison Table */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-100 flex items-center justify-between">
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-sky-600" />
            Overall Test-Set Metrics Comparison
          </h3>
          <span className="text-xs font-mono text-slate-400">seed=42 · epochs=50 · batch=16</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-slate-50/80 border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
                <th className="py-3 px-5">Model</th>
                <th className="py-3 px-3">Input</th>
                <th className="py-3 px-3 text-right">Accuracy</th>
                <th className="py-3 px-3 text-right">Precision (W)</th>
                <th className="py-3 px-3 text-right">Recall (W)</th>
                <th className="py-3 px-3 text-right">F1-Score (W)</th>
                <th className="py-3 px-3 text-right">ROC-AUC (W)</th>
                <th className="py-3 px-3 text-right">Specificity</th>
                <th className="py-3 px-5 text-right">Train Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-sm">
              {benchmarks.map((b) => {
                const m = b.metrics || {};
                const isBestAcc = Math.abs((m.accuracy || 0) - bestAcc) < 1e-6;
                const isBestAuc = Math.abs((m.auc_weighted || 0) - bestAuc) < 1e-6;
                return (
                  <tr key={b.id} className="hover:bg-slate-50/60 transition">
                    <td className="py-3.5 px-5 font-semibold text-slate-900 flex items-center gap-2">
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: CURVE_COLORS[b.id] || '#334155' }}
                      />
                      {b.display_name}
                    </td>
                    <td className="py-3.5 px-3">
                      <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600">
                        {b.input_channels}-Ch
                      </span>
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono tabular-nums">
                      <span className={isBestAcc ? 'font-bold text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded' : 'text-slate-700'}>
                        {((m.accuracy || 0) * 100).toFixed(2)}%
                      </span>
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {((m.precision_weighted || 0) * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {((m.recall_weighted || 0) * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {((m.f1_weighted || 0) * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono tabular-nums">
                      <span className={isBestAuc ? 'font-bold text-sky-700 bg-sky-50 px-1.5 py-0.5 rounded' : 'text-slate-700'}>
                        {((m.auc_weighted || 0) * 100).toFixed(2)}%
                      </span>
                    </td>
                    <td className="py-3.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {((m.specificity_macro || 0) * 100).toFixed(2)}%
                    </td>
                    <td className="py-3.5 px-5 text-right font-mono tabular-nums text-slate-500">
                      <span className="inline-flex items-center gap-1">
                        <Clock className="w-3 h-3" />
                        {(m.training_time_total_sec || 0).toFixed(0)}s
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Interactive 50-Epoch Curves */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-emerald-600" />
              50-Epoch Training &amp; Validation Trajectory
            </h3>
            <p className="text-xs text-slate-500">
              Loaded directly from each model&apos;s <code className="font-mono">train_val_curves.csv</code>
            </p>
          </div>
          <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-semibold">
            {[
              { id: 'val_acc', label: 'Validation Accuracy' },
              { id: 'val_loss', label: 'Validation Loss' },
              { id: 'train_loss', label: 'Training Loss' },
            ].map((opt) => (
              <button
                key={opt.id}
                onClick={() => setCurveMetric(opt.id)}
                className={`px-3 py-1 rounded-md transition ${
                  curveMetric === opt.id
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-500 hover:text-slate-700'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto">
          <defs>
            <clipPath id="benchmark-plot-clip">
              <rect x={padL} y={padT} width={plotW} height={plotH} />
            </clipPath>
          </defs>
          {/* Y-axis grid */}
          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const val = yMin + frac * yRange;
            const y = toY(val);
            return (
              <g key={frac}>
                <line x1={padL} x2={W - padR} y1={y} y2={y} stroke="#e2e8f0" strokeWidth="1" />
                <text
                  x={padL - 8}
                  y={y + 3}
                  textAnchor="end"
                  fill="#64748b"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {curveMetric === 'val_acc' ? `${(val * 100).toFixed(0)}%` : val.toFixed(2)}
                </text>
              </g>
            );
          })}
          {/* X-axis ticks */}
          {[1, 10, 20, 30, 40, 50].map((ep) => (
            <g key={ep}>
              <line x1={toX(ep)} x2={toX(ep)} y1={padT} y2={padT + plotH} stroke="#f1f5f9" strokeWidth="1" />
              <text
                x={toX(ep)}
                y={H - 8}
                textAnchor="middle"
                fill="#64748b"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                Ep {ep}
              </text>
            </g>
          ))}

          <g clipPath="url(#benchmark-plot-clip)">
            {benchmarks.map((b) => {
              const pts = (b.curves || [])
                .map((c) => `${toX(c.epoch).toFixed(1)},${toY(c[curveMetric]).toFixed(1)}`)
                .join(' ');
              return (
                <polyline
                  key={b.id}
                  fill="none"
                  stroke={CURVE_COLORS[b.id] || '#334155'}
                  strokeWidth="2.1"
                  strokeLinejoin="round"
                  points={pts}
                />
              );
            })}
          </g>
        </svg>

        <div className="mt-3 flex flex-wrap items-center gap-5 text-xs text-slate-600">
          {benchmarks.map((b) => (
            <span key={b.id} className="inline-flex items-center gap-1.5 font-medium">
              <span
                className="w-3 h-1 rounded-full"
                style={{ backgroundColor: CURVE_COLORS[b.id] || '#334155' }}
              />
              {b.display_name}
            </span>
          ))}
        </div>
      </div>

      {/* Per-Class Breakdown Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {benchmarks.map((b) => (
          <div key={b.id} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <h4 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                <Layers className="w-4 h-4 text-slate-400" />
                {b.display_name} — Per-Class Report
              </h4>
              <span className="text-[11px] font-mono text-slate-400">n = 1,771</span>
            </div>
            <table className="w-full text-xs">
              <thead>
                <tr className="text-slate-400 uppercase border-b border-slate-100">
                  <th className="py-1.5 text-left font-semibold">Class</th>
                  <th className="py-1.5 text-right font-semibold">Precision</th>
                  <th className="py-1.5 text-right font-semibold">Recall</th>
                  <th className="py-1.5 text-right font-semibold">F1</th>
                  <th className="py-1.5 text-right font-semibold">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-50 font-mono tabular-nums">
                {['Normal', 'AFIB', 'AFLT'].map((cls) => {
                  const row = b.per_class?.[cls] || {};
                  return (
                    <tr key={cls}>
                      <td className="py-2 font-sans font-semibold text-slate-800">{cls}</td>
                      <td className="py-2 text-right text-slate-600">{((row.precision || 0) * 100).toFixed(1)}%</td>
                      <td className="py-2 text-right text-slate-600">{((row.recall || 0) * 100).toFixed(1)}%</td>
                      <td className="py-2 text-right font-semibold text-slate-900">{((row.f1 || 0) * 100).toFixed(1)}%</td>
                      <td className="py-2 text-right text-slate-400">{row.support ?? '-'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ))}
      </div>
    </div>
  );
}

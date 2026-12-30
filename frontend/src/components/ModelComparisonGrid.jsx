import React from 'react';
import { Clock, Cpu, Sparkles } from 'lucide-react';

const CLASS_STYLE = {
  Normal: {
    badge: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    bar: 'bg-emerald-500',
  },
  AFIB: {
    badge: 'bg-rose-50 text-rose-700 border-rose-200',
    bar: 'bg-rose-500',
  },
  AFLT: {
    badge: 'bg-amber-50 text-amber-800 border-amber-200',
    bar: 'bg-amber-500',
  },
};

const MODEL_ORDER = [
  'resnet_attentive_fftv2',
  'cnn_lstm_fftv2',
  'resnet_attentive_no_fftv2',
  'cnn_lstm_no_fftv2',
];

export default function ModelComparisonGrid({ models = {}, activeMode = 'all_four' }) {
  const ordered = MODEL_ORDER.map((id) => models[id]).filter(Boolean);

  return (
    <div>
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className="text-sm font-bold text-slate-900">
            Per-Model Diagnostic Breakdown (EnhancedModelsV2)
          </h3>
          <p className="text-xs text-slate-500">
            Side-by-side 3-class softmax outputs across all 4 trained PyTorch checkpoints
          </p>
        </div>
        <span className="text-[11px] font-mono text-slate-500">
          3-Class Softmax: Normal · AFIB · AFLT
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
        {ordered.map((m) => {
          const isHighlighted =
            activeMode === 'all_four' ||
            (activeMode === 'fft' && m.domain === 'fft') ||
            (activeMode === 'no_fft' && m.domain === 'no_fft');
          const style = CLASS_STYLE[m.predicted_class] || CLASS_STYLE.Normal;

          return (
            <div
              key={m.id}
              className={`rounded-xl border bg-white p-4 transition ${
                isHighlighted
                  ? 'border-slate-200 shadow-sm'
                  : 'border-slate-200/60 opacity-55'
              }`}
            >
              <div className="flex items-start justify-between gap-2 mb-3">
                <div>
                  <div className="flex items-center gap-1.5">
                    <span className="text-sm font-bold text-slate-900">{m.architecture}</span>
                    <span
                      className={`text-[10px] font-semibold uppercase tracking-wide px-1.5 py-0.5 rounded border ${
                        m.domain === 'fft'
                          ? 'bg-sky-50 text-sky-700 border-sky-200'
                          : 'bg-slate-100 text-slate-600 border-slate-200'
                      }`}
                    >
                      {m.domain === 'fft' ? 'FFT + Wavelet (5-Ch)' : 'Time-Domain (2-Ch)'}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center gap-3 text-[11px] text-slate-500 font-mono tabular-nums">
                    <span className="inline-flex items-center gap-1">
                      <Sparkles className="w-3 h-3 text-slate-400" />
                      Test AUC {(m.test_auc * 100).toFixed(2)}%
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <Clock className="w-3 h-3 text-slate-400" />
                      {m.latency_ms.toFixed(1)} ms
                    </span>
                  </div>
                </div>

                <span
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-bold border tabular-nums ${style.badge}`}
                >
                  {m.predicted_class} · {(m.confidence * 100).toFixed(1)}%
                </span>
              </div>

              {/* 3-class probability bars */}
              <div className="space-y-2">
                {['Normal', 'AFIB', 'AFLT'].map((cls) => {
                  const p = m.probabilities?.[cls] ?? 0;
                  const pct = (p * 100).toFixed(1);
                  const barColor = CLASS_STYLE[cls].bar;
                  const isTop = m.predicted_class === cls;
                  return (
                    <div key={cls}>
                      <div className="flex justify-between text-[11px] mb-0.5">
                        <span className={isTop ? 'font-bold text-slate-800' : 'text-slate-500'}>
                          {cls === 'Normal'
                            ? 'Normal Sinus (NORM)'
                            : cls === 'AFIB'
                            ? 'Atrial Fibrillation (AFIB)'
                            : 'Atrial Flutter (AFLT)'}
                        </span>
                        <span
                          className={`font-mono tabular-nums ${
                            isTop ? 'font-bold text-slate-900' : 'text-slate-500'
                          }`}
                        >
                          {pct}%
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ${barColor}`}
                          style={{ width: `${Math.max(p * 100, p > 0 ? 1.2 : 0)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

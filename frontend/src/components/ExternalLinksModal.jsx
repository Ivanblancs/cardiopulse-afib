import React, { useState } from 'react';
import {
  BookMarked,
  Check,
  Copy,
  Database,
  ExternalLink,
  FileCode2,
  Upload,
  X,
} from 'lucide-react';

const BADGE_STYLE = {
  'Primary Thesis Dataset': 'bg-emerald-100 text-emerald-800 border-emerald-200',
  'Arrhythmia Benchmark': 'bg-sky-100 text-sky-800 border-sky-200',
  'AFIB Focused': 'bg-rose-100 text-rose-800 border-rose-200',
  'Normal Baseline': 'bg-teal-100 text-teal-800 border-teal-200',
  'High-Res 12-Lead': 'bg-violet-100 text-violet-800 border-violet-200',
  'Platform Citation': 'bg-slate-100 text-slate-700 border-slate-200',
};

export default function ExternalLinksModal({ open, onClose, databases = [] }) {
  const [copiedId, setCopiedId] = useState(null);

  if (!open) return null;

  const copyCitation = async (id, text) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 2000);
    } catch {
      // Fallback for non-HTTPS contexts
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 2000);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-sm p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-3xl rounded-2xl border border-slate-200 bg-white shadow-2xl overflow-hidden flex flex-col max-h-[88vh]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200 bg-slate-50/90">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-slate-900 text-emerald-400 flex items-center justify-center shadow-sm">
              <Database className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-sm font-extrabold text-slate-900">
                Open-Access ECG Data Sources &amp; Citations (.dat / .hea)
              </h2>
              <p className="text-[11px] text-slate-500">
                Official public repositories where you can download additional WFDB (.dat + .hea) ECG recordings to test these models
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-200/70 transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-5 space-y-4 overflow-y-auto">
          {/* How to Test External Files Banner */}
          <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-3.5">
            <div className="text-xs font-bold text-sky-900 flex items-center gap-1.5 mb-2">
              <Upload className="w-3.5 h-3.5 text-sky-600" />
              How to Test Downloaded .dat &amp; .hea Files
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-[11px] text-sky-900/85">
              <div className="rounded-lg bg-white/80 border border-sky-200/70 p-2.5">
                <strong className="text-sky-950">1. Download a Pair</strong>
                <p className="mt-0.5 text-slate-600">
                  Open any repository below and save both matching <code className="font-mono">.dat</code> and{' '}
                  <code className="font-mono">.hea</code> files.
                </p>
              </div>
              <div className="rounded-lg bg-white/80 border border-sky-200/70 p-2.5">
                <strong className="text-sky-950">2. Upload Both Together</strong>
                <p className="mt-0.5 text-slate-600">
                  Drag &amp; drop (or multi-select) the pair into the <strong>Upload ECG Record</strong> box.
                </p>
              </div>
              <div className="rounded-lg bg-white/80 border border-sky-200/70 p-2.5">
                <strong className="text-sky-950">3. Auto-Preprocessed</strong>
                <p className="mt-0.5 text-slate-600">
                  128–1,000 Hz files auto-resample to 100 Hz (10s window), and <code className="font-mono">MLII</code>{' '}
                  maps to Lead II.
                </p>
              </div>
            </div>
          </div>

          {/* Cited Dataset Cards */}
          <div className="space-y-3">
            {databases.map((db) => {
              const isCopied = copiedId === db.id;
              return (
                <div
                  key={db.id || db.name}
                  className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm hover:border-slate-300 transition space-y-2.5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h3 className="text-sm font-bold text-slate-900">{db.name}</h3>
                        {db.badge && (
                          <span
                            className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
                              BADGE_STYLE[db.badge] || 'bg-slate-100 text-slate-700 border-slate-200'
                            }`}
                          >
                            {db.badge}
                          </span>
                        )}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-3 text-[11px] font-mono text-slate-500">
                        <span className="inline-flex items-center gap-1">
                          <FileCode2 className="w-3 h-3 text-slate-400" />
                          {db.format}
                        </span>
                        <span>· {db.leads}</span>
                        <span>· {db.fs}</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <a
                        href={db.url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 transition"
                      >
                        Dataset Page
                        <ExternalLink className="w-3 h-3 text-slate-400" />
                      </a>
                      <a
                        href={db.files_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition"
                      >
                        Get .dat / .hea
                        <ExternalLink className="w-3 h-3" />
                      </a>
                    </div>
                  </div>

                  <p className="text-xs text-slate-600 leading-relaxed">{db.description}</p>

                  {/* Formal Academic Citation Box */}
                  {db.citation && (
                    <div className="rounded-lg bg-slate-50 border border-slate-200/80 p-3 flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1 mb-1">
                          <BookMarked className="w-3 h-3" />
                          Citation (APA)
                          {db.doi && (
                            <a
                              href={db.doi}
                              target="_blank"
                              rel="noreferrer"
                              className="ml-1.5 font-mono normal-case text-sky-600 hover:underline"
                            >
                              {db.doi.replace('https://', '')}
                            </a>
                          )}
                        </div>
                        <p className="text-[11px] text-slate-700 leading-relaxed select-all">{db.citation}</p>
                      </div>
                      <button
                        type="button"
                        onClick={() => copyCitation(db.id, db.citation)}
                        className={`shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md border text-[11px] font-semibold transition ${
                          isCopied
                            ? 'border-emerald-300 bg-emerald-50 text-emerald-700'
                            : 'border-slate-200 bg-white hover:bg-slate-100 text-slate-600'
                        }`}
                        title="Copy citation to clipboard"
                      >
                        {isCopied ? (
                          <>
                            <Check className="w-3 h-3" />
                            Copied
                          </>
                        ) : (
                          <>
                            <Copy className="w-3 h-3" />
                            Copy
                          </>
                        )}
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-5 py-3 border-t border-slate-200 bg-slate-50/80 text-[11px] text-slate-500">
          <span>All listed repositories are open-access via PhysioNet (Open Data Commons / ODC-By).</span>
          <button
            onClick={onClose}
            className="px-3.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
}

import React from 'react';
import { Download, FileCode2, FileText, Play, X } from 'lucide-react';
import { downloadSamplePairZip } from '../engine/zipUtils';

export default function SampleFileInspectorModal({ preview, onClose, onRunSample, loading }) {
  if (!preview) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 backdrop-blur-sm p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl rounded-2xl border border-slate-200 bg-white shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-200 bg-slate-50/80">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-slate-900 flex items-center justify-center text-emerald-400">
              <FileCode2 className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-900 font-mono">
                {preview.dat_filename} + {preview.hea_filename}
              </h3>
              <p className="text-[11px] text-slate-500">
                PTB-XL WFDB Record Pair · Ground Truth: <strong className="text-slate-700">{preview.ground_truth}</strong>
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
        <div className="p-5 space-y-4 max-h-[75vh] overflow-y-auto">
          {/* File cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-xs font-bold font-mono text-slate-900 truncate">
                  {preview.dat_filename}
                </div>
                <div className="text-[11px] text-slate-500">
                  WFDB 16-bit ECG Signal · {(preview.dat_size_bytes / 1024).toFixed(1)} KB
                </div>
              </div>
              <a
                href={preview.dat_url}
                download={preview.dat_filename}
                className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 hover:border-slate-300 text-xs font-semibold text-slate-700 shadow-sm transition"
              >
                <Download className="w-3.5 h-3.5 text-sky-600" />
                .dat
              </a>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-xs font-bold font-mono text-slate-900 truncate">
                  {preview.hea_filename}
                </div>
                <div className="text-[11px] text-slate-500">
                  WFDB Header Metadata · {preview.hea_size_bytes} bytes
                </div>
              </div>
              <a
                href={preview.hea_url}
                download={preview.hea_filename}
                className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-slate-200 hover:border-slate-300 text-xs font-semibold text-slate-700 shadow-sm transition"
              >
                <Download className="w-3.5 h-3.5 text-emerald-600" />
                .hea
              </a>
            </div>
          </div>

          {/* .hea raw contents */}
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs font-bold text-slate-700 flex items-center gap-1.5">
                <FileText className="w-3.5 h-3.5 text-emerald-600" />
                {preview.hea_filename} (WFDB Header Contents)
              </span>
              <span className="text-[10px] font-mono text-slate-400">12 Leads · 100 Hz · 1,000 samples</span>
            </div>
            <pre className="rounded-xl bg-[#09111b] text-emerald-300 font-mono text-[11px] leading-relaxed p-3.5 overflow-x-auto border border-slate-800">
              {preview.hea_content}
            </pre>
          </div>

          {/* .dat binary hex preview */}
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs font-bold text-slate-700 flex items-center gap-1.5">
                <FileCode2 className="w-3.5 h-3.5 text-sky-600" />
                {preview.dat_filename} (First 64 Bytes Hex Preview)
              </span>
              <span className="text-[10px] font-mono text-slate-400">
                {preview.dat_size_bytes.toLocaleString()} bytes total
              </span>
            </div>
            <div className="rounded-xl bg-[#09111b] text-sky-300 font-mono text-[11px] leading-relaxed p-3.5 break-words border border-slate-800">
              {preview.dat_hex_preview}
            </div>
          </div>
        </div>

        {/* Footer Actions */}
        <div className="flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-t border-slate-200 bg-slate-50/80">
          <button
            type="button"
            onClick={() => downloadSamplePairZip(preview)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 transition"
          >
            <Download className="w-3.5 h-3.5" />
            Download Pair (.zip)
          </button>

          <div className="flex items-center gap-2">
            <button
              onClick={onClose}
              className="px-3 py-2 rounded-lg text-xs font-semibold text-slate-600 hover:bg-slate-200/70 transition"
            >
              Close
            </button>
            <button
              disabled={loading}
              onClick={() => {
                onRunSample(preview.id);
                onClose();
              }}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition"
            >
              <Play className="w-3.5 h-3.5" />
              Load &amp; Run Inference
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

import React, { useMemo, useState, useRef } from 'react';
import { Activity, Eye, Flame, ZoomIn, ZoomOut } from 'lucide-react';

const MARKER_CONFIG = {
  p_peaks: { label: 'P', color: '#a78bfa' },
  q_peaks: { label: 'Q', color: '#f59e0b' },
  r_peaks: { label: 'R', color: '#f43f5e' },
  s_peaks: { label: 'S', color: '#fb923c' },
  t_peaks: { label: 'T', color: '#2dd4bf' },
};

export default function EcgMonitor({
  leadII = [],
  leadV1 = [],
  pqrstII = {},
  pqrstV1 = {},
  attentionMap = null,
  leadsUsed = ['II', 'V1'],
}) {
  const [zoom, setZoom] = useState(1); // 1 = 10s, 2 = 5s, 4 = 2.5s
  const [windowStart, setWindowStart] = useState(0);
  const [showMarkers, setShowMarkers] = useState(true);
  const [showAttention, setShowAttention] = useState(true);
  const [leadView, setLeadView] = useState('both'); // 'both' | 'ii' | 'v1'
  const [hoverIdx, setHoverIdx] = useState(null);
  const svgRef = useRef(null);

  const totalSamples = leadII.length || 1000;
  const visibleCount = Math.round(totalSamples / zoom);
  const maxStart = Math.max(0, totalSamples - visibleCount);
  const startIdx = Math.min(windowStart, maxStart);
  const endIdx = Math.min(totalSamples, startIdx + visibleCount);

  const handleZoom = (newZoom) => {
    setZoom(newZoom);
    const newVisible = Math.round(totalSamples / newZoom);
    setWindowStart((prev) => Math.min(prev, Math.max(0, totalSamples - newVisible)));
  };

  const width = 960;
  const singleHeight = leadView === 'both' ? 168 : 260;
  const padX = 44;
  const padY = 20;
  const plotW = width - padX - 16;

  const buildTrace = (data, marks, traceColor, label, yOffset) => {
    const slice = data.slice(startIdx, endIdx);
    if (!slice.length) return null;

    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < slice.length; i++) {
      if (slice[i] < minV) minV = slice[i];
      if (slice[i] > maxV) maxV = slice[i];
    }
    const span = Math.max(maxV - minV, 1e-3);
    minV -= span * 0.14;
    maxV += span * 0.14;
    const range = maxV - minV;

    const plotH = singleHeight - padY * 2;
    const toX = (localIdx) => padX + (localIdx / Math.max(slice.length - 1, 1)) * plotW;
    const toY = (val) => yOffset + padY + (1 - (val - minV) / range) * plotH;

    const points = slice.map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(' ');

    // Attention overlay bins mapped to 0..totalSamples
    const attRects = [];
    if (showAttention && attentionMap && attentionMap.length > 0) {
      const binWidthSamples = totalSamples / attentionMap.length;
      attentionMap.forEach((weight, bIdx) => {
        const bStart = bIdx * binWidthSamples;
        const bEnd = (bIdx + 1) * binWidthSamples;
        if (bEnd < startIdx || bStart > endIdx) return;
        const x1 = toX(Math.max(0, bStart - startIdx));
        const x2 = toX(Math.min(slice.length - 1, bEnd - startIdx));
        if (weight > 0.25) {
          attRects.push(
            <rect
              key={`att-${label}-${bIdx}`}
              x={x1}
              y={yOffset + 8}
              width={Math.max(1, x2 - x1)}
              height={singleHeight - 16}
              fill="#f59e0b"
              fillOpacity={(weight - 0.2) * 0.24}
            />
          );
        }
      });
    }

    // PQRST peak dots
    const markerEls = [];
    if (showMarkers && marks) {
      Object.entries(MARKER_CONFIG).forEach(([key, cfg]) => {
        const arr = marks[key] || [];
        arr.forEach((sampleIdx, idx) => {
          if (sampleIdx >= startIdx && sampleIdx < endIdx) {
            const localIdx = sampleIdx - startIdx;
            const cx = toX(localIdx);
            const cy = toY(data[sampleIdx]);
            markerEls.push(
              <g key={`${label}-${key}-${idx}`}>
                <circle cx={cx} cy={cy} r={key === 'r_peaks' ? 3.5 : 2.6} fill={cfg.color} stroke="#09111b" strokeWidth="1" />
                {zoom >= 2 && (
                  <text
                    x={cx}
                    y={cy - 7}
                    textAnchor="middle"
                    fill={cfg.color}
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                    fontWeight="600"
                  >
                    {cfg.label}
                  </text>
                )}
              </g>
            );
          }
        });
      });
    }

    return (
      <g key={label}>
        {attRects}
        {/* Lead label badge */}
        <rect x={8} y={yOffset + 12} width={32} height={20} rx={4} fill="#112236" stroke="#1e3a5f" strokeWidth="1" />
        <text
          x={24}
          y={yOffset + 25}
          textAnchor="middle"
          fill={traceColor}
          fontSize="10"
          fontWeight="700"
          fontFamily="JetBrains Mono, monospace"
        >
          {label}
        </text>
        {/* Zero baseline */}
        <line
          x1={padX}
          x2={padX + plotW}
          y1={toY(0)}
          y2={toY(0)}
          stroke="#1e3a5f"
          strokeDasharray="3 4"
          strokeWidth="1"
        />
        <polyline
          fill="none"
          stroke={traceColor}
          strokeWidth="1.65"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={points}
        />
        {markerEls}
      </g>
    );
  };

  const totalHeight = leadView === 'both' ? singleHeight * 2 + 28 : singleHeight + 28;

  const gridLines = useMemo(() => {
    const lines = [];
    const majorCols = 10;
    const minorCols = 50;
    for (let i = 0; i <= minorCols; i++) {
      const x = padX + (i / minorCols) * plotW;
      const isMajor = i % (minorCols / majorCols) === 0;
      lines.push(
        <line
          key={`v-${i}`}
          x1={x}
          x2={x}
          y1={6}
          y2={totalHeight - 22}
          stroke={isMajor ? '#183049' : '#0f2032'}
          strokeWidth={isMajor ? 1 : 0.6}
        />
      );
      if (isMajor) {
        const sec = ((startIdx + (i / minorCols) * visibleCount) / 100).toFixed(1);
        lines.push(
          <text
            key={`t-${i}`}
            x={x}
            y={totalHeight - 7}
            textAnchor="middle"
            fill="#64748b"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            {sec}s
          </text>
        );
      }
    }
    const rows = leadView === 'both' ? 16 : 10;
    for (let r = 0; r <= rows; r++) {
      const y = 6 + (r / rows) * (totalHeight - 28);
      lines.push(
        <line
          key={`h-${r}`}
          x1={padX}
          x2={padX + plotW}
          y1={y}
          y2={y}
          stroke={r % 4 === 0 ? '#183049' : '#0f2032'}
          strokeWidth={r % 4 === 0 ? 1 : 0.6}
        />
      );
    }
    return lines;
  }, [startIdx, visibleCount, totalHeight, leadView, plotW]);

  const handleMouseMove = (e) => {
    if (!svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const scaleX = width / rect.width;
    const mx = (e.clientX - rect.left) * scaleX;
    if (mx < padX || mx > padX + plotW) {
      setHoverIdx(null);
      return;
    }
    const frac = (mx - padX) / plotW;
    const idx = Math.min(endIdx - 1, Math.max(startIdx, Math.round(startIdx + frac * (visibleCount - 1))));
    setHoverIdx(idx);
  };

  const hoverX =
    hoverIdx !== null ? padX + ((hoverIdx - startIdx) / Math.max(visibleCount - 1, 1)) * plotW : null;

  return (
    <div className="rounded-xl border border-slate-200 bg-[#09111b] shadow-sm overflow-hidden">
      {/* Monitor Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 bg-[#0d1826] border-b border-slate-800/80">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
          <Activity className="w-4 h-4 text-emerald-400" />
          <span className="text-xs font-semibold tracking-wider uppercase text-slate-200">
            Dual-Lead Clinical ECG Monitor
          </span>
          <span className="hidden sm:inline-block text-[11px] font-mono text-slate-400 bg-slate-900/90 px-2 py-0.5 rounded border border-slate-800">
            100 Hz · 10.0s · Bandpass 0.5–40 Hz
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {/* Lead Selector */}
          <div className="inline-flex rounded-md bg-slate-900 p-0.5 border border-slate-800 text-[11px] font-medium">
            {[
              { id: 'both', label: 'II + V1' },
              { id: 'ii', label: `Lead ${leadsUsed[0] || 'II'}` },
              { id: 'v1', label: `Lead ${leadsUsed[1] || 'V1'}` },
            ].map((opt) => (
              <button
                key={opt.id}
                onClick={() => setLeadView(opt.id)}
                className={`px-2 py-1 rounded transition ${
                  leadView === opt.id
                    ? 'bg-slate-700 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {/* Toggle PQRST */}
          <button
            onClick={() => setShowMarkers((v) => !v)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium border transition ${
              showMarkers
                ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
                : 'bg-slate-900 text-slate-400 border-slate-800 hover:text-slate-200'
            }`}
          >
            <Eye className="w-3 h-3" />
            PQRST
          </button>

          {/* Toggle Attention */}
          {attentionMap && (
            <button
              onClick={() => setShowAttention((v) => !v)}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-medium border transition ${
                showAttention
                  ? 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                  : 'bg-slate-900 text-slate-400 border-slate-800 hover:text-slate-200'
              }`}
              title="Highlight regions weighted highest by ResNet-Attentive's temporal attention layer"
            >
              <Flame className="w-3 h-3" />
              Attention
            </button>
          )}

          {/* Zoom Controls */}
          <div className="inline-flex items-center rounded-md bg-slate-900 border border-slate-800 p-0.5 text-[11px] font-mono">
            {[1, 2, 4].map((z) => (
              <button
                key={z}
                onClick={() => handleZoom(z)}
                className={`px-2 py-1 rounded transition ${
                  zoom === z ? 'bg-sky-500/20 text-sky-300 font-semibold' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {z}x
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* ECG Canvas */}
      <div className="relative px-2 py-2 select-none">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${totalHeight}`}
          className="w-full h-auto block cursor-crosshair"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {gridLines}

          {leadView === 'both' && (
            <>
              {buildTrace(leadII, pqrstII, '#10b981', leadsUsed[0] || 'II', 0)}
              <line
                x1={padX}
                x2={padX + plotW}
                y1={singleHeight}
                y2={singleHeight}
                stroke="#1e293b"
                strokeWidth="1.5"
              />
              {buildTrace(leadV1, pqrstV1, '#38bdf8', leadsUsed[1] || 'V1', singleHeight)}
            </>
          )}
          {leadView === 'ii' && buildTrace(leadII, pqrstII, '#10b981', leadsUsed[0] || 'II', 0)}
          {leadView === 'v1' && buildTrace(leadV1, pqrstV1, '#38bdf8', leadsUsed[1] || 'V1', 0)}

          {/* Crosshair */}
          {hoverX !== null && (
            <line
              x1={hoverX}
              x2={hoverX}
              y1={6}
              y2={totalHeight - 22}
              stroke="#94a3b8"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
          )}
        </svg>

        {/* Floating Live Telemetry Readout */}
        {hoverIdx !== null && (
          <div className="pointer-events-none absolute top-3 right-4 bg-slate-950/90 border border-slate-700/80 rounded-lg px-3 py-1.5 text-[11px] font-mono text-slate-200 shadow-lg flex items-center gap-3 tabular-nums">
            <span className="text-slate-400">t = {(hoverIdx / 100).toFixed(2)}s</span>
            <span className="text-emerald-400">
              {leadsUsed[0] || 'II'}: {leadII[hoverIdx]?.toFixed(3)}
            </span>
            <span className="text-sky-400">
              {leadsUsed[1] || 'V1'}: {leadV1[hoverIdx]?.toFixed(3)}
            </span>
          </div>
        )}
      </div>

      {/* Bottom Scrubber & Legend */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2 bg-[#0d1826] border-t border-slate-800/80 text-[11px]">
        <div className="flex flex-wrap items-center gap-3">
          {showMarkers &&
            Object.entries(MARKER_CONFIG).map(([key, cfg]) => (
              <span key={key} className="inline-flex items-center gap-1 text-slate-300 font-mono">
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: cfg.color }} />
                {cfg.label}
              </span>
            ))}
          {showAttention && attentionMap && (
            <span className="inline-flex items-center gap-1.5 text-amber-300/90">
              <span className="w-3 h-2 rounded-sm bg-amber-400/50 border border-amber-400/60" />
              ResNet Attention Weight
            </span>
          )}
        </div>

        {zoom > 1 ? (
          <div className="flex items-center gap-2 min-w-[200px]">
            <ZoomOut className="w-3.5 h-3.5 text-slate-400" />
            <input
              type="range"
              min={0}
              max={maxStart}
              value={startIdx}
              onChange={(e) => setWindowStart(Number(e.target.value))}
              className="w-40 accent-sky-400 cursor-pointer"
            />
            <ZoomIn className="w-3.5 h-3.5 text-slate-400" />
            <span className="font-mono text-slate-400 tabular-nums">
              {(startIdx / 100).toFixed(1)}s–{(endIdx / 100).toFixed(1)}s
            </span>
          </div>
        ) : (
          <span className="text-slate-500 font-mono">Hover strip to inspect · Zoom 2x/4x for PQRST labels</span>
        )}
      </div>
    </div>
  );
}

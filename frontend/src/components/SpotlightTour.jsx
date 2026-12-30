import React, { useEffect, useState, useCallback, useRef } from 'react';
import { ArrowLeft, ArrowRight, CheckCircle2, Compass, X } from 'lucide-react';

export const TOUR_STEPS = [
  {
    target: '[data-tour="upload-card"]',
    title: 'Upload or Quick-Load ECG Files',
    body: 'Drag & drop any WFDB (.dat + .hea) pair or .csv file here, or click Normal, AFIB, or AFLT to stage a real sample pair and run 4-model inference.',
    preferredSide: 'right',
  },
  {
    target: '[data-tour="ensemble-mode"]',
    title: 'Switch Ensemble Mode',
    body: 'Compare the 4-Model Combined AUC-weighted ensemble against the 5-channel FFT + Wavelet models or the 2-channel Time-Domain Bandpass models.',
    preferredSide: 'right',
  },
  {
    target: '[data-tour="sample-list"]',
    title: 'Built-in PTB-XL Sample Files (12 Pairs)',
    body: 'Click any record to expand its .dat and .hea files underneath—you can inspect the raw WFDB header, download individual files or a .zip pair, and analyze it instantly.',
    preferredSide: 'right',
  },
  {
    target: '[data-tour="verdict-banner"]',
    title: 'Diagnostic Verdict & Consensus',
    body: 'Shows the predicted cardiac rhythm (Normal, AFIB, or AFLT), ensemble confidence, how many of the 4 PyTorch models agree, and pipeline latency.',
    preferredSide: 'bottom',
  },
  {
    target: '[data-tour="clinical-telemetry"]',
    title: 'Clinical Rhythm & HRV Telemetry',
    body: 'Automatic NeuroKit2 rhythm analysis reports Heart Rate (BPM), Mean R-R interval, RR Irregularity (SDNN), RMSSD, and P-Wave detection ratio.',
    preferredSide: 'bottom',
  },
  {
    target: '[data-tour="ecg-monitor"]',
    title: 'Interactive Dual-Lead ECG Monitor',
    body: 'Inspect Lead II & Lead V1 on a 100 Hz clinical grid. Toggle PQRST markers, zoom 2x/4x to pan beats, and view the amber ResNet-Attentive temporal attention heatmap.',
    preferredSide: 'top',
  },
  {
    target: '[data-tour="model-grid"]',
    title: 'Per-Model 4-Checkpoint Breakdown',
    body: 'See individual 3-class softmax probabilities, PTB-XL test AUC, and live inference latency side-by-side for both CNN-LSTM and ResNet-Attentive checkpoints.',
    preferredSide: 'top',
  },
  {
    target: '[data-tour="spectrum-panel"]',
    title: 'FFT Spectrum & db4 Wavelet Features',
    body: 'Inspect the 0–40 Hz FFT magnitude spectrum (highlighting the 4–10 Hz atrial band) or switch to the Daubechies-4 (db4) wavelet detail features fed to the FFTv2 models.',
    preferredSide: 'top',
  },
  {
    target: '[data-tour="header-actions"]',
    title: 'Benchmarks, Data Sources, Thesis PDF & Replay',
    body: 'Switch to Thesis Benchmarks for 50-epoch curves, open Data Sources for PhysioNet citations, read the full 237-page Thesis PDF, or click Page Tour anytime to replay.',
    preferredSide: 'bottom',
  },
];

const PAD = 8;
const POPOVER_W = 340;
const POPOVER_FALLBACK_H = 250;

export default function SpotlightTour({ open, onClose }) {
  const [stepIdx, setStepIdx] = useState(0);
  const [rect, setRect] = useState(null);
  const [popoverH, setPopoverH] = useState(POPOVER_FALLBACK_H);
  const popoverRef = useRef(null);

  const currentStep = TOUR_STEPS[stepIdx];

  const measureTarget = useCallback(() => {
    if (!open || !currentStep) return;
    const el = document.querySelector(currentStep.target);
    if (!el) {
      setRect(null);
      return;
    }
    const r = el.getBoundingClientRect();
    setRect((prev) => {
      if (
        prev &&
        Math.abs(prev.top - r.top) < 0.5 &&
        Math.abs(prev.left - r.left) < 0.5 &&
        Math.abs(prev.width - r.width) < 0.5 &&
        Math.abs(prev.height - r.height) < 0.5
      ) {
        return prev;
      }
      return {
        top: r.top,
        left: r.left,
        width: r.width,
        height: r.height,
        bottom: r.bottom,
        right: r.right,
      };
    });
    if (popoverRef.current) {
      const ph = popoverRef.current.getBoundingClientRect().height;
      if (ph > 0) setPopoverH((prev) => (Math.abs(prev - ph) > 1 ? ph : prev));
    }
  }, [open, currentStep]);

  // Reset to step 0 when opened
  useEffect(() => {
    if (open) setStepIdx(0);
  }, [open]);

  // Scroll element into view and continuously track rect via rAF so spotlight stays pixel-locked
  useEffect(() => {
    if (!open || !currentStep) return;

    const el = document.querySelector(currentStep.target);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'center', inline: 'nearest' });
    }

    let rafId = null;
    const tick = () => {
      measureTarget();
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [open, stepIdx, currentStep, measureTarget]);

  // Keyboard navigation
  useEffect(() => {
    if (!open) return;
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
      if (e.key === 'ArrowRight') setStepIdx((s) => Math.min(TOUR_STEPS.length - 1, s + 1));
      if (e.key === 'ArrowLeft') setStepIdx((s) => Math.max(0, s - 1));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open || !currentStep) return null;

  const vw = typeof window !== 'undefined' ? window.innerWidth : 1280;
  const vh = typeof window !== 'undefined' ? window.innerHeight : 800;

  // Compute clamped spotlight box
  const spot = rect
    ? {
        top: Math.max(4, rect.top - PAD),
        left: Math.max(4, rect.left - PAD),
        width: Math.min(vw - 8, rect.width + PAD * 2),
        height: Math.min(vh - 8, rect.height + PAD * 2),
      }
    : null;

  // Smart popover positioning relative to spotlight box (always clamped inside viewport)
  const computePopoverStyle = () => {
    const ph = Math.max(popoverH, 180);
    if (!spot) {
      return {
        top: Math.max(24, vh / 2 - ph / 2),
        left: Math.max(16, vw / 2 - POPOVER_W / 2),
        width: Math.min(POPOVER_W, vw - 32),
      };
    }

    const gap = 14;
    const w = Math.min(POPOVER_W, vw - 24);
    const side = currentStep.preferredSide || 'bottom';

    const canRight = spot.left + spot.width + gap + w <= vw - 12;
    const canLeft = spot.left - gap - w >= 12;
    const canBottom = spot.top + spot.height + gap + ph <= vh - 12;
    const canTop = spot.top - gap - ph >= 12;

    let top = 20;
    let left = 20;

    if (side === 'right' && canRight) {
      left = spot.left + spot.width + gap;
      top = spot.top;
    } else if (side === 'left' && canLeft) {
      left = spot.left - gap - w;
      top = spot.top;
    } else if (side === 'bottom' && canBottom) {
      top = spot.top + spot.height + gap;
      left = spot.left + spot.width / 2 - w / 2;
    } else if (side === 'top' && canTop) {
      top = spot.top - gap - ph;
      left = spot.left + spot.width / 2 - w / 2;
    } else if (canBottom) {
      top = spot.top + spot.height + gap;
      left = spot.left + spot.width / 2 - w / 2;
    } else if (canTop) {
      top = spot.top - gap - ph;
      left = spot.left + spot.width / 2 - w / 2;
    } else if (canRight) {
      left = spot.left + spot.width + gap;
      top = spot.top;
    } else {
      top = vh - ph - 20;
      left = vw - w - 20;
    }

    // Strict viewport clamp so popover never clips off any edge
    top = Math.min(vh - ph - 16, Math.max(16, top));
    left = Math.min(vw - w - 16, Math.max(16, left));

    return { top, left, width: w };
  };

  const popStyle = computePopoverStyle();
  const isLast = stepIdx === TOUR_STEPS.length - 1;

  return (
    <div className="fixed inset-0 z-[100] pointer-events-auto">
      {/* Clickable transparent backdrop to dismiss */}
      <div className="fixed inset-0" onClick={onClose} />

      {/* Spotlight Cutout Ring */}
      {spot ? (
        <div
          className="fixed rounded-xl pointer-events-none transition-[width,height] duration-150 ease-out ring-2 ring-emerald-400"
          style={{
            top: spot.top,
            left: spot.left,
            width: spot.width,
            height: spot.height,
            boxShadow: '0 0 0 9999px rgba(15, 23, 42, 0.68), 0 0 24px rgba(16, 185, 129, 0.45)',
          }}
        />
      ) : (
        <div className="fixed inset-0 bg-slate-950/65 pointer-events-none" />
      )}

      {/* Floating Tour Tooltip Card */}
      <div
        ref={popoverRef}
        className="fixed z-[101] rounded-2xl border border-slate-200 bg-white shadow-2xl overflow-hidden transition-[top,left] duration-150 ease-out"
        style={popStyle}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Accent Strip */}
        <div className="flex items-center justify-between px-4 py-2.5 bg-slate-900 text-white">
          <div className="flex items-center gap-2">
            <Compass className="w-4 h-4 text-emerald-400" />
            <span className="text-[11px] font-mono font-semibold uppercase tracking-wider text-slate-200">
              Step {stepIdx + 1} of {TOUR_STEPS.length}
            </span>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-md text-slate-400 hover:text-white hover:bg-white/10 transition"
            title="Close tour (Esc)"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Body */}
        <div className="p-4">
          <h3 className="text-sm font-extrabold text-slate-900">{currentStep.title}</h3>
          <p className="mt-1.5 text-xs text-slate-600 leading-relaxed">{currentStep.body}</p>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-2 px-4 py-3 bg-slate-50 border-t border-slate-200">
          {/* Step Dots */}
          <div className="flex items-center gap-1">
            {TOUR_STEPS.map((_, i) => (
              <button
                key={i}
                onClick={() => setStepIdx(i)}
                aria-label={`Jump to step ${i + 1}`}
                className={`h-1.5 rounded-full transition-all ${
                  i === stepIdx ? 'w-4 bg-slate-900' : 'w-1.5 bg-slate-300 hover:bg-slate-400'
                }`}
              />
            ))}
          </div>

          <div className="flex items-center gap-1.5">
            {stepIdx === 0 ? (
              <button
                onClick={onClose}
                className="px-2.5 py-1.5 rounded-lg text-[11px] font-semibold text-slate-500 hover:text-slate-800 transition"
              >
                Skip
              </button>
            ) : (
              <button
                onClick={() => setStepIdx((s) => Math.max(0, s - 1))}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-100 text-[11px] font-semibold text-slate-700 transition"
              >
                <ArrowLeft className="w-3 h-3" />
                Back
              </button>
            )}

            {isLast ? (
              <button
                onClick={onClose}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-[11px] font-semibold transition shadow-sm"
              >
                <CheckCircle2 className="w-3.5 h-3.5" />
                Finish Tour
              </button>
            ) : (
              <button
                onClick={() => setStepIdx((s) => Math.min(TOUR_STEPS.length - 1, s + 1))}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-[11px] font-semibold transition shadow-sm"
              >
                Next
                <ArrowRight className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

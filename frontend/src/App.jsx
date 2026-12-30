import React, { useEffect, useState, useRef } from 'react';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  BarChart2,
  CheckCircle2,
  Compass,
  Download,
  ExternalLink,
  Eye,
  FileCode2,
  FileText,
  FileUp,
  FolderArchive,
  Globe,
  HeartPulse,
  Layers,
  Loader2,
  Play,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import EcgMonitor from './components/EcgMonitor';
import SpectrumChart from './components/SpectrumChart';
import ModelComparisonGrid from './components/ModelComparisonGrid';
import BenchmarksView from './components/BenchmarksView';
import SampleFileInspectorModal from './components/SampleFileInspectorModal';
import SpotlightTour from './components/SpotlightTour';
import ExternalLinksModal from './components/ExternalLinksModal';
import { initOnnxModels, runFullBrowserAnalysis } from './engine/onnxEngine';
import { parseCsvEcg, parseWfdbRecord } from './engine/wfdbParser';
import { downloadAllSamplesZip, downloadSamplePairZip } from './engine/zipUtils';
import { THESIS_PDF_URL } from './constants';

const VERDICT_THEMES = {
  Normal: {
    bg: 'bg-emerald-50/70',
    border: 'border-emerald-200',
    accent: 'text-emerald-700',
    pill: 'bg-emerald-600 text-white',
    icon: CheckCircle2,
    note: 'Regular sinus rhythm pattern detected with consistent R-R intervals.',
  },
  AFIB: {
    bg: 'bg-rose-50/75',
    border: 'border-rose-200',
    accent: 'text-rose-700',
    pill: 'bg-rose-600 text-white',
    icon: AlertCircle,
    note: 'Atrial fibrillation signature detected — irregularly irregular R-R intervals / fibrillatory activity.',
  },
  AFLT: {
    bg: 'bg-amber-50/80',
    border: 'border-amber-200',
    accent: 'text-amber-800',
    pill: 'bg-amber-600 text-white',
    icon: AlertTriangle,
    note: 'Atrial flutter signature detected — rapid organized atrial waveform / sawtooth flutter activity.',
  },
};

const SAMPLE_BADGE = {
  Normal: 'bg-emerald-100 text-emerald-700',
  AFIB: 'bg-rose-100 text-rose-700',
  AFLT: 'bg-amber-100 text-amber-800',
};

export default function App() {
  const [activeTab, setActiveTab] = useState('workbench'); // 'workbench' | 'benchmarks'
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [benchmarks, setBenchmarks] = useState([]);
  const [selectedSampleId, setSelectedSampleId] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [ensembleMode, setEnsembleMode] = useState('all_four'); // 'all_four' | 'fft' | 'no_fft'
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [sampleFilter, setSampleFilter] = useState('ALL');

  // Upload, sample & external URL state
  const [pendingFiles, setPendingFiles] = useState([]);
  const [stagedSample, setStagedSample] = useState(null);
  const [filePreview, setFilePreview] = useState(null);
  const [externalSources, setExternalSources] = useState({ presets: [], databases: [] });
  const [externalModalOpen, setExternalModalOpen] = useState(false);
  const [tourOpen, setTourOpen] = useState(false);
  const tourAutoTriggeredRef = useRef(false);
  const [csvFs, setCsvFs] = useState('100');
  const [isDragging, setIsDragging] = useState(false);
  const [runInfo, setRunInfo] = useState({ count: 0, timestamp: null, summary: null, flash: false });
  const [hasUnrunStaged, setHasUnrunStaged] = useState(false);
  const fileInputRef = useRef(null);
  const verdictRef = useRef(null);

  const closeTour = () => {
    setTourOpen(false);
    try {
      localStorage.setItem('cardiopulse_tour_seen_v2', 'true');
    } catch {
      // ignore storage errors
    }
  };

  const startTour = () => {
    setExternalModalOpen(false);
    setFilePreview(null);
    if (activeTab !== 'workbench') {
      setActiveTab('workbench');
      setTimeout(() => setTourOpen(true), 140);
    } else {
      setTourOpen(true);
    }
  };

  // Auto-start spotlight tour on first visit once initial ECG analysis is rendered
  useEffect(() => {
    if (!analysis || tourAutoTriggeredRef.current) return;
    tourAutoTriggeredRef.current = true;
    try {
      if (localStorage.getItem('cardiopulse_tour_seen_v2') !== 'true') {
        const t = setTimeout(() => setTourOpen(true), 350);
        return () => clearTimeout(t);
      }
    } catch {
      // ignore storage errors
    }
  }, [analysis]);

  const markRunCompleted = (data) => {
    const ens = data?.inference?.ensembles?.all_four;
    const nowStr = new Date().toLocaleTimeString([], { hour12: false });
    const summary = ens
      ? `${ens.predicted_full_name} (${(ens.confidence * 100).toFixed(1)}%) · ${data.total_pipeline_ms.toFixed(0)} ms`
      : 'Analysis complete';
    setRunInfo((prev) => ({
      count: prev.count + 1,
      timestamp: nowStr,
      summary,
      flash: true,
    }));
    setTimeout(() => {
      setRunInfo((prev) => ({ ...prev, flash: false }));
    }, 900);
  };

  const [modelLoadProgress, setModelLoadProgress] = useState({ loaded: 0, total: 4, label: 'Initializing WASM...' });

  useEffect(() => {
    async function init() {
      try {
        // Load static catalog & benchmarks in parallel with ONNX WASM sessions
        const [sRes, bRes, extRes] = await Promise.all([
          fetch('/data/samples.json'),
          fetch('/data/benchmarks.json'),
          fetch('/data/external_sources.json'),
        ]);
        const sData = await sRes.json();
        const bData = await bRes.json();
        const extData = extRes.ok ? await extRes.json() : { databases: [] };
        const loadedSamples = sData.samples || [];
        setSamples(loadedSamples);
        setBenchmarks(bData.models || []);
        setExternalSources(extData);

        const hData = await initOnnxModels((loaded, total, label) => {
          setModelLoadProgress({ loaded, total, label });
        });
        setHealth(hData);

        // Auto-analyze the first AFIB sample 100% client-side in browser
        const defaultSample =
          loadedSamples.find((s) => s.ground_truth === 'AFIB') || loadedSamples[0];
        if (defaultSample) {
          analyzeSample(defaultSample.id, defaultSample);
        }
      } catch (err) {
        setError(`Failed to initialize in-browser ONNX Runtime models: ${err.message}`);
      }
    }
    init();
  }, []);

  const analyzeSample = async (sampleId, sampleObj = null) => {
    const matched = sampleObj || samples.find((s) => s.id === sampleId) || null;
    if (!matched) return;
    setSelectedSampleId(sampleId);
    setStagedSample(matched);
    setPendingFiles([]);
    setLoading(true);
    setError(null);
    try {
      const [datRes, heaRes] = await Promise.all([fetch(matched.dat_url), fetch(matched.hea_url)]);
      if (!datRes.ok || !heaRes.ok) throw new Error('Could not load sample WFDB files.');
      const [datBuf, heaText] = await Promise.all([datRes.arrayBuffer(), heaRes.text()]);
      const ecgInfo = parseWfdbRecord(datBuf, heaText);
      const data = await runFullBrowserAnalysis(ecgInfo, {
        type: 'sample',
        id: matched.id,
        name: matched.record_name,
        ground_truth: matched.ground_truth,
        ground_truth_full: matched.ground_truth_full,
        dataset: matched.dataset,
      });
      setAnalysis(data);
      setHasUnrunStaged(false);
      markRunCompleted(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const stageSampleFilesInUploader = async (sample, autoRun = false) => {
    setError(null);
    setSelectedSampleId(sample.id);
    setStagedSample(sample);
    try {
      const [datRes, heaRes] = await Promise.all([fetch(sample.dat_url), fetch(sample.hea_url)]);
      const [datBlob, heaBlob] = await Promise.all([datRes.blob(), heaRes.blob()]);
      const datFile = new File([datBlob], sample.dat_filename, { type: 'application/octet-stream' });
      const heaFile = new File([heaBlob], sample.hea_filename, { type: 'text/plain' });
      setPendingFiles([datFile, heaFile]);
      if (autoRun) {
        setHasUnrunStaged(false);
        await runUploadWithFiles([datFile, heaFile], sample);
      } else {
        setHasUnrunStaged(true);
      }
    } catch (err) {
      setError(`Could not load sample files: ${err.message}`);
    }
  };

  const openSampleInspector = async (sampleId) => {
    const sample = samples.find((s) => s.id === sampleId);
    if (!sample) return;
    try {
      const [datRes, heaRes] = await Promise.all([fetch(sample.dat_url), fetch(sample.hea_url)]);
      const [datBuf, heaText] = await Promise.all([datRes.arrayBuffer(), heaRes.text()]);
      const headBytes = new Uint8Array(datBuf, 0, Math.min(64, datBuf.byteLength));
      const hexPreview = Array.from(headBytes, (b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' ');
      setFilePreview({
        ...sample,
        dat_hex_preview: hexPreview,
        hea_content: heaText,
      });
    } catch (err) {
      setError(err.message);
    }
  };

  const handleFileSelection = (fileList) => {
    const arr = Array.from(fileList || []);
    if (!arr.length) return;
    setPendingFiles(arr);
    setStagedSample(null);
    setHasUnrunStaged(true);
    setError(null);
  };

  const runUploadWithFiles = async (filesToUpload, sampleMeta = null) => {
    if (!filesToUpload.length) return;
    setLoading(true);
    setError(null);
    if (!sampleMeta) setSelectedSampleId(null);
    try {
      const byExt = {};
      for (const f of filesToUpload) {
        const lower = f.name.toLowerCase();
        if (lower.endsWith('.dat')) byExt.dat = f;
        else if (lower.endsWith('.hea')) byExt.hea = f;
        else if (lower.endsWith('.csv')) byExt.csv = f;
      }

      let ecgInfo;
      let sourceMeta;
      if (byExt.dat) {
        if (!byExt.hea) {
          throw new Error('WFDB .dat file requires its matching .hea header file.');
        }
        const [datBuf, heaText] = await Promise.all([byExt.dat.arrayBuffer(), byExt.hea.text()]);
        ecgInfo = parseWfdbRecord(datBuf, heaText);
        sourceMeta = {
          type: 'upload_wfdb',
          name: `${byExt.dat.name} + ${byExt.hea.name}`,
          ground_truth: sampleMeta?.ground_truth || null,
          ground_truth_full: sampleMeta?.ground_truth_full || null,
        };
      } else if (byExt.csv) {
        const csvText = await byExt.csv.text();
        ecgInfo = parseCsvEcg(csvText, Number(csvFs) || 100);
        sourceMeta = {
          type: 'upload_csv',
          name: byExt.csv.name,
          ground_truth: null,
        };
      } else {
        throw new Error('Unsupported file type. Please upload WFDB (.dat + .hea) or .csv files.');
      }

      const data = await runFullBrowserAnalysis(ecgInfo, sourceMeta);
      setAnalysis(data);
      setHasUnrunStaged(false);
      markRunCompleted(data);
      if (verdictRef.current) {
        verdictRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleUploadAnalyze = async () => {
    await runUploadWithFiles(pendingFiles, stagedSample);
  };

  const activeEnsemble = analysis?.inference?.ensembles?.[ensembleMode] || analysis?.inference?.ensembles?.all_four;
  const verdictTheme = VERDICT_THEMES[activeEnsemble?.predicted_class] || VERDICT_THEMES.Normal;
  const VerdictIcon = verdictTheme.icon;

  const attentionMap =
    ensembleMode === 'no_fft'
      ? analysis?.inference?.attention_maps?.resnet_attentive_no_fftv2
      : analysis?.inference?.attention_maps?.resnet_attentive_fftv2;

  const leadIIClinical = analysis?.clinical?.lead_ii || {};
  const filteredSamples =
    sampleFilter === 'ALL' ? samples : samples.filter((s) => s.ground_truth === sampleFilter);

  const hasCsvPending = pendingFiles.some((f) => f.name.toLowerCase().endsWith('.csv'));

  return (
    <div className="min-h-screen flex flex-col bg-[#f4f7fa]">
      {/* Top Clinical Header */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-15 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-slate-900 flex items-center justify-center shadow-sm">
              <HeartPulse className="w-5 h-5 text-emerald-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-extrabold tracking-tight text-slate-900">
                  CardioPulse AFIB
                </h1>
                <span className="hidden sm:inline-flex text-[10px] font-mono font-semibold uppercase tracking-wider px-2 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">
                  EnhancedModelsV2 · Nov 2025
                </span>
              </div>
              <p className="text-[11px] text-slate-500">
                CNN-LSTM &amp; ResNet-Attentive ECG Arrhythmia Diagnostic Workbench
              </p>
            </div>
          </div>

          <div data-tour="header-actions" className="flex flex-wrap items-center gap-2">
            {/* Navigation Tabs */}
            <nav className="inline-flex rounded-lg bg-slate-100 p-1 text-xs font-semibold shrink-0">
              <button
                onClick={() => setActiveTab('workbench')}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md transition whitespace-nowrap ${
                  activeTab === 'workbench'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Activity className="w-3.5 h-3.5 shrink-0" />
                Workbench
              </button>
              <button
                onClick={() => setActiveTab('benchmarks')}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md transition whitespace-nowrap ${
                  activeTab === 'benchmarks'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <BarChart2 className="w-3.5 h-3.5 shrink-0" />
                Benchmarks
              </button>
            </nav>

            {/* Data Sources, Thesis PDF & Page Tour Buttons */}
            <button
              onClick={() => setExternalModalOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-sky-200 bg-sky-50 hover:bg-sky-100 text-sky-800 text-xs font-semibold transition whitespace-nowrap shrink-0"
              title="Cited public websites where you can download .dat & .hea ECG datasets"
            >
              <Globe className="w-3.5 h-3.5 text-sky-600 shrink-0" />
              <span className="hidden sm:inline">Data Sources</span>
            </button>

            <a
              href={THESIS_PDF_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-emerald-200 bg-emerald-50 hover:bg-emerald-100 text-emerald-800 text-xs font-semibold transition whitespace-nowrap shrink-0"
              title="Download the full 237-page Thesis Manuscript PDF"
            >
              <FileText className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
              <span className="hidden sm:inline">Thesis PDF</span>
            </a>

            <button
              onClick={startTour}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-slate-700 text-xs font-semibold transition whitespace-nowrap shrink-0"
              title="Start interactive spotlight tour of the page"
            >
              <Compass className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
              <span className="hidden sm:inline">Page Tour</span>
            </button>

            {/* Runtime Status Pill */}
            <div className="hidden xl:flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 text-[11px] font-mono whitespace-nowrap shrink-0">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  health?.models_loaded === 4 ? 'bg-emerald-500' : 'bg-amber-400 animate-pulse'
                }`}
              />
              <span className="text-slate-700 font-semibold">
                {health
                  ? `${health.models_loaded}/4 ONNX`
                  : `Loading (${modelLoadProgress.loaded}/${modelLoadProgress.total})`}
              </span>
              {health?.device && <span className="text-slate-400">· WASM</span>}
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        {error && (
          <div className="mb-4 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 flex items-center gap-2.5">
            <AlertCircle className="w-4 h-4 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        )}

        {activeTab === 'benchmarks' ? (
          <BenchmarksView benchmarks={benchmarks} />
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            {/* LEFT RAIL: Upload + Built-in PTB-XL Samples */}
            <aside className="lg:col-span-3 space-y-4">
              {/* ECG Upload Card */}
              <div data-tour="upload-card" className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3 flex items-center gap-1.5">
                  <Upload className="w-3.5 h-3.5 text-sky-600" />
                  Upload ECG Record
                </h2>

                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDragging(false);
                    handleFileSelection(e.dataTransfer.files);
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  className={`cursor-pointer rounded-lg border-2 border-dashed p-3.5 text-center transition ${
                    isDragging
                      ? 'border-sky-500 bg-sky-50/70'
                      : 'border-slate-200 hover:border-slate-300 bg-slate-50/60'
                  }`}
                >
                  <FileUp className="w-5 h-5 mx-auto text-slate-400 mb-1" />
                  <p className="text-xs font-semibold text-slate-700">
                    Drop WFDB (<code className="font-mono">.dat + .hea</code>) or{' '}
                    <code className="font-mono">.csv</code>
                  </p>
                  <p className="text-[11px] text-slate-400 mt-0.5">
                    Click to select both .dat and .hea together
                  </p>
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept=".dat,.hea,.csv"
                    className="hidden"
                    onChange={(e) => handleFileSelection(e.target.files)}
                  />
                </div>

                {/* Quick-Load Sample .dat + .hea Pairs */}
                {samples.length > 0 && (
                  <div className="mt-3">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400 mb-1.5">
                      Quick-Load Sample .dat + .hea Pair
                    </div>
                    <div className="grid grid-cols-3 gap-1.5">
                      {['Normal', 'AFIB', 'AFLT'].map((cls) => {
                        const first = samples.find((s) => s.ground_truth === cls);
                        if (!first) return null;
                        return (
                          <button
                            key={cls}
                            type="button"
                            onClick={() => stageSampleFilesInUploader(first, false)}
                            className={`px-2 py-1.5 rounded-lg border text-[11px] font-semibold transition text-center ${
                              stagedSample?.id === first.id && pendingFiles.length > 0
                                ? 'border-slate-900 bg-slate-900 !text-white shadow-sm'
                                : 'border-slate-200 bg-slate-50 hover:bg-slate-100 text-slate-700'
                            }`}
                            title={`Load ${first.dat_filename} + ${first.hea_filename} into uploader`}
                          >
                            {cls}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* External Cited Data Sources Launcher */}
                <button
                  type="button"
                  onClick={() => setExternalModalOpen(true)}
                  className="mt-3 w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border border-sky-200 bg-sky-50/70 hover:bg-sky-100/80 text-sky-800 text-xs font-semibold transition"
                >
                  <Globe className="w-3.5 h-3.5 text-sky-600" />
                  Where to Get .dat &amp; .hea Files (Citations)
                </button>

                {/* Staged Files Box (.dat + .hea or .csv) */}
                {pendingFiles.length > 0 && (
                  <div className="mt-3 space-y-2.5">
                    <div className="rounded-lg bg-slate-900 text-slate-100 border border-slate-800 p-2.5 space-y-1.5">
                      <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                        <span>Staged Files ({pendingFiles.length})</span>
                        <button
                          type="button"
                          onClick={() => {
                            setPendingFiles([]);
                            setStagedSample(null);
                          }}
                          className="text-slate-400 hover:text-white inline-flex items-center gap-0.5"
                        >
                          <X className="w-3 h-3" /> Clear
                        </button>
                      </div>
                      {pendingFiles.map((f) => {
                        const isHea = f.name.toLowerCase().endsWith('.hea');
                        return (
                          <div
                            key={f.name}
                            className="flex items-center justify-between gap-2 rounded bg-slate-800/80 px-2 py-1.5 text-[11px] font-mono"
                          >
                            <span className="inline-flex items-center gap-1.5 truncate">
                              {isHea ? (
                                <FileText className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                              ) : (
                                <FileCode2 className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                              )}
                              <span className="truncate">{f.name}</span>
                            </span>
                            <span className="text-slate-400 shrink-0 text-[10px]">
                              {f.size >= 1024 ? `${(f.size / 1024).toFixed(1)} KB` : `${f.size} B`}
                            </span>
                          </div>
                        );
                      })}
                    </div>

                    {hasCsvPending && (
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <label className="text-slate-600 font-medium">CSV Sampling Rate (Hz)</label>
                        <input
                          type="number"
                          value={csvFs}
                          onChange={(e) => setCsvFs(e.target.value)}
                          className="w-20 rounded-md border border-slate-300 px-2 py-1 text-xs font-mono text-right"
                        />
                      </div>
                    )}

                    <button
                      onClick={handleUploadAnalyze}
                      disabled={loading}
                      className="w-full py-2.5 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-700 active:scale-[0.99] disabled:opacity-60 text-white text-xs font-semibold transition flex items-center justify-center gap-1.5 shadow-sm"
                    >
                      {loading ? (
                        <>
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          Running 4 PyTorch Models...
                        </>
                      ) : (
                        <>
                          <Sparkles className="w-3.5 h-3.5" />
                          Run 4-Model Inference
                        </>
                      )}
                    </button>

                    {hasUnrunStaged ? (
                      <div className="rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] font-medium text-amber-800">
                        Files staged — click <strong>Run 4-Model Inference</strong> above to analyze.
                      </div>
                    ) : (
                      runInfo.summary && (
                        <div
                          className={`rounded-lg border px-2.5 py-2 text-[11px] transition-all duration-300 ${
                            runInfo.flash
                              ? 'bg-emerald-100 border-emerald-400 text-emerald-900 font-semibold'
                              : 'bg-emerald-50/70 border-emerald-200 text-emerald-800'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="inline-flex items-center gap-1 font-semibold">
                              <CheckCircle2 className="w-3 h-3 text-emerald-600 shrink-0" />
                              Run #{runInfo.count} Complete
                            </span>
                            <span className="font-mono text-[10px] text-emerald-700">{runInfo.timestamp}</span>
                          </div>
                          <div className="mt-0.5 text-[10px] font-mono text-emerald-700 truncate">
                            {runInfo.summary}
                          </div>
                        </div>
                      )
                    )}
                  </div>
                )}
              </div>

              {/* Inference Mode Selector */}
              <div data-tour="ensemble-mode" className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2.5 flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-emerald-600" />
                  Ensemble Verdict Mode
                </h2>
                <div className="space-y-1.5">
                  {[
                    {
                      id: 'all_four',
                      title: '4-Model Combined Ensemble',
                      desc: 'AUC-weighted fusion of FFT + Time-Domain',
                    },
                    {
                      id: 'fft',
                      title: 'FFT + Wavelet (5-Ch)',
                      desc: 'CNN-LSTM & ResNet-Attentive FFTv2',
                    },
                    {
                      id: 'no_fft',
                      title: 'Time-Domain Bandpass (2-Ch)',
                      desc: 'CNN-LSTM & ResNet-Attentive No-FFTv2',
                    },
                  ].map((m) => (
                    <button
                      key={m.id}
                      onClick={() => setEnsembleMode(m.id)}
                      className={`w-full text-left rounded-lg border px-3 py-2 transition ${
                        ensembleMode === m.id
                          ? 'border-slate-900 bg-slate-900 text-white'
                          : 'border-slate-200 bg-white hover:bg-slate-50 text-slate-800'
                      }`}
                    >
                      <div className="text-xs font-bold">{m.title}</div>
                      <div
                        className={`text-[11px] ${
                          ensembleMode === m.id ? 'text-slate-300' : 'text-slate-500'
                        }`}
                      >
                        {m.desc}
                      </div>
                    </button>
                  ))}
                </div>
              </div>

              {/* Built-in PTB-XL Sample Browser */}
              <div data-tour="sample-list" className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="flex items-center justify-between gap-2 mb-2.5">
                  <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
                    PTB-XL Sample Files ({samples.length})
                  </h2>
                  <button
                    type="button"
                    onClick={() => downloadAllSamplesZip(samples)}
                    className="inline-flex items-center gap-1 text-[10px] font-semibold text-sky-700 hover:text-sky-900 bg-sky-50 hover:bg-sky-100 border border-sky-200 px-2 py-0.5 rounded-md transition"
                    title="Download all 12 sample .dat + .hea pairs as a ZIP"
                  >
                    <FolderArchive className="w-3 h-3" />
                    All .zip
                  </button>
                </div>

                {/* Filter Pills */}
                <div className="flex gap-1 mb-3">
                  {['ALL', 'Normal', 'AFIB', 'AFLT'].map((f) => (
                    <button
                      key={f}
                      onClick={() => setSampleFilter(f)}
                      className={`flex-1 py-1 rounded-md text-[11px] font-semibold transition ${
                        sampleFilter === f
                          ? 'bg-slate-900 text-white'
                          : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                      }`}
                    >
                      {f}
                    </button>
                  ))}
                </div>

                <div className="space-y-2 max-h-[420px] overflow-y-auto pr-1">
                  {filteredSamples.map((s) => {
                    const active = selectedSampleId === s.id;
                    return (
                      <div
                        key={s.id}
                        className={`rounded-lg border transition overflow-hidden ${
                          active
                            ? 'border-sky-500 bg-sky-50/60 shadow-sm'
                            : 'border-slate-200/80 hover:border-slate-300 bg-white'
                        }`}
                      >
                        <button
                          onClick={() => stageSampleFilesInUploader(s, true)}
                          disabled={loading}
                          className="w-full flex items-center justify-between px-3 py-2 text-left"
                        >
                          <div>
                            <div className="text-xs font-mono font-bold text-slate-900">
                              {s.record_name}
                            </div>
                            <div className="text-[10px] text-slate-500">{s.ground_truth_full}</div>
                          </div>
                          <span
                            className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${
                              SAMPLE_BADGE[s.ground_truth] || 'bg-slate-100 text-slate-700'
                            }`}
                          >
                            {s.ground_truth}
                          </span>
                        </button>

                        {/* Revealed .dat + .hea files when clicked/selected */}
                        {active && (
                          <div className="px-2.5 pb-2.5 pt-1.5 border-t border-sky-200/70 bg-white/85 space-y-2">
                            <div className="space-y-1">
                              <div className="flex items-center justify-between gap-1.5 rounded bg-slate-50 border border-slate-200/80 px-2 py-1 text-[11px] font-mono">
                                <span className="inline-flex items-center gap-1.5 text-slate-800 truncate">
                                  <FileCode2 className="w-3 h-3 text-sky-600 shrink-0" />
                                  <span className="truncate">{s.dat_filename}</span>
                                </span>
                                <div className="flex items-center gap-1.5 shrink-0">
                                  <span className="text-[10px] text-slate-400">
                                    {(s.dat_size_bytes / 1024).toFixed(1)} KB
                                  </span>
                                  <a
                                    href={s.dat_url}
                                    download={s.dat_filename}
                                    onClick={(e) => e.stopPropagation()}
                                    className="text-sky-600 hover:text-sky-800"
                                    title={`Download ${s.dat_filename}`}
                                  >
                                    <Download className="w-3 h-3" />
                                  </a>
                                </div>
                              </div>

                              <div className="flex items-center justify-between gap-1.5 rounded bg-slate-50 border border-slate-200/80 px-2 py-1 text-[11px] font-mono">
                                <span className="inline-flex items-center gap-1.5 text-slate-800 truncate">
                                  <FileText className="w-3 h-3 text-emerald-600 shrink-0" />
                                  <span className="truncate">{s.hea_filename}</span>
                                </span>
                                <div className="flex items-center gap-1.5 shrink-0">
                                  <span className="text-[10px] text-slate-400">
                                    {s.hea_size_bytes} B
                                  </span>
                                  <a
                                    href={s.hea_url}
                                    download={s.hea_filename}
                                    onClick={(e) => e.stopPropagation()}
                                    className="text-emerald-600 hover:text-emerald-800"
                                    title={`Download ${s.hea_filename}`}
                                  >
                                    <Download className="w-3 h-3" />
                                  </a>
                                </div>
                              </div>
                            </div>

                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                onClick={() => openSampleInspector(s.id)}
                                className="flex-1 inline-flex items-center justify-center gap-1 py-1 px-2 rounded-md border border-slate-200 bg-white hover:bg-slate-50 text-[11px] font-semibold text-slate-700 transition"
                              >
                                <Eye className="w-3 h-3 text-slate-500" />
                                Inspect
                              </button>
                              <button
                                type="button"
                                onClick={() => downloadSamplePairZip(s)}
                                className="flex-1 inline-flex items-center justify-center gap-1 py-1 px-2 rounded-md border border-slate-200 bg-white hover:bg-slate-50 text-[11px] font-semibold text-slate-700 transition"
                              >
                                <Download className="w-3 h-3 text-sky-600" />
                                Pair .zip
                              </button>
                              <button
                                type="button"
                                disabled={loading}
                                onClick={() => stageSampleFilesInUploader(s, true)}
                                className="inline-flex items-center justify-center gap-1 py-1 px-2.5 rounded-md bg-slate-900 hover:bg-slate-800 text-[11px] font-semibold text-white transition"
                                title="Re-run inference with these .dat + .hea files"
                              >
                                <Play className="w-3 h-3" />
                                Run
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </aside>

            {/* MAIN DIAGNOSTIC CANVAS */}
            <section className="lg:col-span-9 space-y-5">
              {loading && !analysis && (
                <div className="rounded-xl border border-slate-200 bg-white p-14 text-center">
                  <Loader2 className="w-8 h-8 animate-spin text-sky-600 mx-auto mb-3" />
                  <p className="text-sm font-semibold text-slate-700">
                    Running FFT + db4 Wavelet preprocessing &amp; 4-model ONNX inference in browser...
                  </p>
                </div>
              )}

              {!loading && !analysis && !error && (
                <div className="rounded-xl border border-slate-200 bg-white p-14 text-center">
                  <Loader2 className="w-8 h-8 animate-spin text-emerald-600 mx-auto mb-3" />
                  <p className="text-sm font-semibold text-slate-700">
                    Loading ONNX Runtime Web models ({modelLoadProgress.loaded}/{modelLoadProgress.total})...
                  </p>
                  <p className="text-xs text-slate-500 mt-1 font-mono">{modelLoadProgress.label}</p>
                </div>
              )}

              {analysis && activeEnsemble && (
                <>
                  {/* Diagnostic Verdict Hero */}
                  <div
                    data-tour="verdict-banner"
                    ref={verdictRef}
                    className={`relative rounded-xl border p-5 shadow-sm transition-all duration-300 ${verdictTheme.bg} ${verdictTheme.border} ${
                      runInfo.flash ? 'ring-2 ring-sky-400 ring-offset-2' : ''
                    } ${loading ? 'opacity-75' : ''}`}
                  >
                    {loading && (
                      <div className="mb-3 flex items-center gap-2 rounded-lg bg-slate-900 text-white px-3 py-1.5 text-xs font-medium">
                        <Loader2 className="w-3.5 h-3.5 animate-spin text-emerald-400" />
                        Running FFT + db4 Wavelet preprocessing &amp; 4-model PyTorch inference...
                      </div>
                    )}
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div className="space-y-1.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                            {activeEnsemble.name}
                          </span>
                          <span className="text-slate-300">·</span>
                          <span className="text-[11px] font-mono text-slate-600">
                            Record: <strong>{analysis.source?.name}</strong>
                          </span>
                          {analysis.source?.dat_url && (
                            <a
                              href={analysis.source.dat_url}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-0.5 text-[11px] font-mono text-sky-700 hover:underline"
                            >
                              .dat <ExternalLink className="w-2.5 h-2.5" />
                            </a>
                          )}
                          {analysis.source?.hea_url && (
                            <a
                              href={analysis.source.hea_url}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-0.5 text-[11px] font-mono text-emerald-700 hover:underline"
                            >
                              .hea <ExternalLink className="w-2.5 h-2.5" />
                            </a>
                          )}
                          {runInfo.timestamp && (
                            <>
                              <span className="text-slate-300">·</span>
                              <span className="text-[11px] font-mono text-slate-500">
                                Run #{runInfo.count} @ {runInfo.timestamp}
                              </span>
                            </>
                          )}
                          {analysis.source?.ground_truth && (
                            <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded-full bg-white/90 border border-slate-200 text-slate-700">
                              <ShieldCheck className="w-3 h-3 text-emerald-600" />
                              Ground Truth: {analysis.source.ground_truth}
                              {analysis.source.ground_truth === activeEnsemble.predicted_class
                                ? ' (Match)'
                                : ' (Mismatch)'}
                            </span>
                          )}
                        </div>

                        <div className="flex flex-wrap items-center gap-3">
                          <VerdictIcon className={`w-7 h-7 ${verdictTheme.accent}`} />
                          <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
                            {activeEnsemble.predicted_full_name}
                          </h2>
                          <span
                            className={`px-3 py-1 rounded-full text-xs font-bold font-mono tabular-nums ${verdictTheme.pill}`}
                          >
                            {(activeEnsemble.confidence * 100).toFixed(1)}% confidence
                          </span>
                        </div>
                        <p className="text-xs text-slate-600">{verdictTheme.note}</p>
                      </div>

                      {/* Right Verdict Metadata */}
                      <div className="flex items-center gap-2.5">
                        <div className="rounded-lg bg-white/90 border border-slate-200/80 px-3.5 py-2 text-center">
                          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                            Consensus
                          </div>
                          <div className="text-base font-extrabold font-mono text-slate-900 tabular-nums">
                            {activeEnsemble.agreement}
                          </div>
                        </div>
                        <div className="rounded-lg bg-white/90 border border-slate-200/80 px-3.5 py-2 text-center">
                          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                            Pipeline
                          </div>
                          <div className="text-base font-extrabold font-mono text-slate-900 tabular-nums">
                            {analysis.total_pipeline_ms.toFixed(0)} ms
                          </div>
                        </div>
                        {loading && (
                          <div className="p-2 rounded-lg bg-white border border-slate-200">
                            <Loader2 className="w-5 h-5 animate-spin text-sky-600" />
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Ensemble 3-class bar summary */}
                    <div className="mt-4 pt-3.5 border-t border-slate-200/70 grid grid-cols-3 gap-3">
                      {[
                        { cls: 'Normal', label: 'Normal Sinus', color: 'bg-emerald-500' },
                        { cls: 'AFIB', label: 'Atrial Fibrillation', color: 'bg-rose-500' },
                        { cls: 'AFLT', label: 'Atrial Flutter', color: 'bg-amber-500' },
                      ].map((item) => {
                        const prob = activeEnsemble.probabilities?.[item.cls] ?? 0;
                        return (
                          <div key={item.cls} className="bg-white/80 rounded-lg px-3 py-2 border border-slate-200/60">
                            <div className="flex items-center justify-between text-[11px] mb-1">
                              <span className="font-semibold text-slate-700">{item.label}</span>
                              <span className="font-mono font-bold text-slate-900 tabular-nums">
                                {(prob * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div className="h-1.5 rounded-full bg-slate-200/80 overflow-hidden">
                              <div
                                className={`h-full rounded-full ${item.color} transition-all duration-500`}
                                style={{ width: `${Math.max(prob * 100, prob > 0 ? 1.5 : 0)}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Clinical Rhythm & HRV Telemetry Strip */}
                  <div data-tour="clinical-telemetry" className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                    {[
                      {
                        label: 'Heart Rate',
                        value: leadIIClinical.heart_rate_bpm ? `${leadIIClinical.heart_rate_bpm}` : '--',
                        unit: 'BPM',
                        sub: `${leadIIClinical.r_peak_count || 0} R-peaks / 10s`,
                      },
                      {
                        label: 'Mean R-R',
                        value: leadIIClinical.mean_rr_ms ? `${leadIIClinical.mean_rr_ms}` : '--',
                        unit: 'ms',
                        sub: `CV: ${leadIIClinical.rr_cv ?? 0}`,
                      },
                      {
                        label: 'RR Irregularity',
                        value: leadIIClinical.sdnn_ms ? `${leadIIClinical.sdnn_ms}` : '--',
                        unit: 'ms SDNN',
                        sub: leadIIClinical.irregular_rr ? 'Elevated variability' : 'Regular rhythm',
                        alert: leadIIClinical.irregular_rr,
                      },
                      {
                        label: 'RMSSD',
                        value: leadIIClinical.rmssd_ms ? `${leadIIClinical.rmssd_ms}` : '--',
                        unit: 'ms',
                        sub: `pNN50: ${leadIIClinical.pnn50_pct ?? 0}%`,
                      },
                      {
                        label: 'P-Wave Ratio',
                        value:
                          leadIIClinical.p_wave_ratio !== undefined
                            ? `${Math.round(leadIIClinical.p_wave_ratio * 100)}%`
                            : '--',
                        unit: 'P / R',
                        sub: `${leadIIClinical.p_peak_count || 0} P-waves found`,
                        alert: leadIIClinical.p_waves_diminished,
                      },
                    ].map((stat) => (
                      <div
                        key={stat.label}
                        className="rounded-xl border border-slate-200 bg-white px-3.5 py-3 shadow-sm"
                      >
                        <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                          {stat.label}
                        </div>
                        <div className="mt-1 flex items-baseline gap-1 font-mono tabular-nums">
                          <span className="text-lg font-extrabold text-slate-900">{stat.value}</span>
                          <span className="text-[11px] text-slate-500">{stat.unit}</span>
                        </div>
                        <div
                          className={`mt-0.5 text-[11px] truncate ${
                            stat.alert ? 'text-rose-600 font-semibold' : 'text-slate-500'
                          }`}
                        >
                          {stat.sub}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Interactive Clinical ECG Monitor */}
                  <div data-tour="ecg-monitor">
                    <EcgMonitor
                      leadII={analysis.waveforms?.lead_ii}
                      leadV1={analysis.waveforms?.lead_v1}
                      pqrstII={analysis.clinical?.lead_ii?.pqrst_marks}
                      pqrstV1={analysis.clinical?.lead_v1?.pqrst_marks}
                      attentionMap={attentionMap}
                      leadsUsed={analysis.signal_info?.leads_used}
                    />
                  </div>

                  {/* 4-Model Side-by-Side Predictions */}
                  <div data-tour="model-grid">
                    <ModelComparisonGrid
                      models={analysis.inference?.models}
                      activeMode={ensembleMode}
                    />
                  </div>

                  {/* FFT Spectrum & Signal Diagnostics */}
                  <div data-tour="spectrum-panel" className="grid grid-cols-1 xl:grid-cols-12 gap-4">
                    <div className="xl:col-span-8">
                      <SpectrumChart
                        spectrum={analysis.spectrum}
                        wavelet={analysis.waveforms?.wavelet_db4_ii}
                      />
                    </div>
                    <div className="xl:col-span-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm flex flex-col justify-between">
                      <div>
                        <h3 className="text-sm font-bold text-slate-900 mb-2">
                          Signal &amp; Preprocessing Metadata
                        </h3>
                        <dl className="divide-y divide-slate-100 text-xs">
                          <div className="py-2 flex justify-between">
                            <dt className="text-slate-500">Leads Analyzed</dt>
                            <dd className="font-mono font-semibold text-slate-900">
                              {(analysis.signal_info?.leads_used || []).join(' + ')}
                            </dd>
                          </div>
                          <div className="py-2 flex justify-between">
                            <dt className="text-slate-500">Input Rate → Model Rate</dt>
                            <dd className="font-mono text-slate-800">
                              {analysis.signal_info?.original_fs_hz} Hz → 100 Hz
                            </dd>
                          </div>
                          <div className="py-2 flex justify-between">
                            <dt className="text-slate-500">Window Length</dt>
                            <dd className="font-mono text-slate-800">
                              1,000 samples ({analysis.signal_info?.duration_sec}s)
                            </dd>
                          </div>
                          <div className="py-2 flex justify-between">
                            <dt className="text-slate-500">FFTv2 Feature Tensor</dt>
                            <dd className="font-mono text-sky-700 font-semibold">(1, 1000, 5)</dd>
                          </div>
                          <div className="py-2 flex justify-between">
                            <dt className="text-slate-500">No-FFTv2 Feature Tensor</dt>
                            <dd className="font-mono text-slate-700 font-semibold">(1, 1000, 2)</dd>
                          </div>
                          <div className="py-2 flex justify-between">
                            <dt className="text-slate-500">Dominant Freq (II / V1)</dt>
                            <dd className="font-mono text-slate-800">
                              {analysis.spectrum?.dominant_freq_ii_hz} / {analysis.spectrum?.dominant_freq_v1_hz} Hz
                            </dd>
                          </div>
                        </dl>
                      </div>

                      {analysis.signal_info?.warnings?.length > 0 && (
                        <div className="mt-3 rounded-lg bg-amber-50 border border-amber-200 p-2.5 text-[11px] text-amber-800">
                          {analysis.signal_info.warnings.join(' ')}
                        </div>
                      )}
                    </div>
                  </div>
                </>
              )}
            </section>
          </div>
        )}
      </main>

      {/* Interactive On-Page Spotlight Tour */}
      <SpotlightTour open={tourOpen} onClose={closeTour} />

      {/* Cited External ECG Data Sources Modal */}
      <ExternalLinksModal
        open={externalModalOpen}
        onClose={() => setExternalModalOpen(false)}
        databases={externalSources.databases}
      />

      {/* Sample File Inspector Modal */}
      <SampleFileInspectorModal
        preview={filePreview}
        onClose={() => setFilePreview(null)}
        onRunSample={(id) => {
          const s = samples.find((item) => item.id === id);
          if (s) stageSampleFilesInUploader(s, true);
          else analyzeSample(id);
        }}
        loading={loading}
      />

      {/* Footer */}
      <footer className="mt-8 border-t border-slate-200 bg-white py-4 px-6 text-center text-[11px] text-slate-500 space-y-1">
        <div className="font-medium text-slate-600">
          Comparative Analysis of CNN-LSTM and ResNet-Attentive Models in ECG-Based Atrial Fibrillation Classification through Fast Fourier Transform
        </div>
        <div className="flex flex-wrap items-center justify-center gap-x-2 gap-y-1 text-slate-500">
          <span>University of Cabuyao · College of Computing Studies (Dec 2025)</span>
          <span className="text-slate-300">·</span>
          <span>Blanca, C. I. C., Castillejos, J. D. K., &amp; Ode, K. B. N.</span>
          <span className="text-slate-300">·</span>
          <a
            href={THESIS_PDF_URL}
            target="_blank"
            rel="noreferrer"
            className="text-emerald-700 hover:text-emerald-900 font-semibold hover:underline inline-flex items-center gap-1"
          >
            Download Full Thesis (PDF)
            <ExternalLink className="w-2.5 h-2.5" />
          </a>
        </div>
        <div className="text-[10px] text-slate-400">
          Academic research prototype — not intended for standalone clinical diagnosis.
        </div>
      </footer>
    </div>
  );
}

import * as ort from 'onnxruntime-web/wasm';
import {
  computeFftSpectrum,
  extractClinicalFeatures,
  preprocessFftEnhanced,
  preprocessNonFft,
  TARGET_LEN,
} from './signalProcessing';

// Serve WASM runtime directly from /ort/ (zero external CDN dependency, works offline & on Cloudflare Pages)
ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1; // Safe without SharedArrayBuffer / COOP-COEP headers on static hosts

export const CLASS_LABELS = ['Normal', 'AFIB', 'AFLT'];
export const CLASS_FULL_NAMES = {
  Normal: 'Normal Sinus Rhythm',
  AFIB: 'Atrial Fibrillation',
  AFLT: 'Atrial Flutter',
};

export const MODEL_SPECS = [
  {
    id: 'cnn_lstm_fftv2',
    display_name: 'CNN-LSTM (FFT + Wavelet)',
    short_name: 'CNN-LSTM FFT',
    architecture: 'CNN-LSTM',
    domain: 'fft',
    channels: 5,
    onnxUrl: '/models/cnn_lstm_fftv2.onnx',
    testAuc: 0.9941,
  },
  {
    id: 'cnn_lstm_no_fftv2',
    display_name: 'CNN-LSTM (Time-Domain)',
    short_name: 'CNN-LSTM No-FFT',
    architecture: 'CNN-LSTM',
    domain: 'no_fft',
    channels: 2,
    onnxUrl: '/models/cnn_lstm_no_fftv2.onnx',
    testAuc: 0.9886,
  },
  {
    id: 'resnet_attentive_fftv2',
    display_name: 'ResNet-Attentive (FFT + Wavelet)',
    short_name: 'ResNet-Att FFT',
    architecture: 'ResNet-Attentive',
    domain: 'fft',
    channels: 5,
    onnxUrl: '/models/resnet_attentive_fftv2.onnx',
    testAuc: 0.9936,
    hasAttention: true,
  },
  {
    id: 'resnet_attentive_no_fftv2',
    display_name: 'ResNet-Attentive (Time-Domain)',
    short_name: 'ResNet-Att No-FFT',
    architecture: 'ResNet-Attentive',
    domain: 'no_fft',
    channels: 2,
    onnxUrl: '/models/resnet_attentive_no_fftv2.onnx',
    testAuc: 0.9975,
    hasAttention: true,
  },
];

const sessions = {};
let initPromise = null;

function softmax(logits) {
  const arr = Array.from(logits);
  const maxVal = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export async function initOnnxModels(onProgress = null) {
  if (initPromise) return initPromise;

  initPromise = (async () => {
    let loadedCount = 0;
    const status = {};

    for (const spec of MODEL_SPECS) {
      try {
        const session = await ort.InferenceSession.create(spec.onnxUrl, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        sessions[spec.id] = session;
        loadedCount += 1;
        status[spec.id] = { loaded: true, display_name: spec.display_name };
        if (onProgress) onProgress(loadedCount, MODEL_SPECS.length, spec.display_name);
      } catch (err) {
        status[spec.id] = { loaded: false, display_name: spec.display_name, error: err.message };
        console.error(`Failed to load ONNX model ${spec.id}:`, err);
      }
    }

    if (loadedCount === 0) {
      initPromise = null;
      throw new Error('Failed to initialize browser ONNX Runtime models.');
    }

    return {
      status: 'ok',
      device: 'Browser WASM',
      models_loaded: loadedCount,
      models: status,
    };
  })();

  return initPromise;
}

export async function runFullBrowserAnalysis(ecgInfo, sourceMeta) {
  await initOnnxModels();
  const tStart = performance.now();

  const { leadII, leadV1, fs } = ecgInfo;

  // 1. Exact DSP preprocessing matching enhancepreprocessed.py
  const noFft = preprocessNonFft(leadII, leadV1, fs);
  const fftEnh = preprocessFftEnhanced(leadII, leadV1, fs);

  const tensorFft = new ort.Tensor('float32', fftEnh.tensorData, [1, TARGET_LEN, 5]);
  const tensorNoFft = new ort.Tensor('float32', noFft.tensorData, [1, TARGET_LEN, 2]);

  // 2. Run all 4 ONNX models directly in the browser
  const modelResults = {};
  const attentionMaps = {};

  for (const spec of MODEL_SPECS) {
    const session = sessions[spec.id];
    if (!session) continue;

    const inp = spec.domain === 'fft' ? tensorFft : tensorNoFft;
    const t0 = performance.now();
    const outputs = await session.run({ input: inp });
    const latencyMs = performance.now() - t0;

    const logits = outputs.logits.data;
    const probs = softmax(logits);
    let predIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[predIdx]) predIdx = i;
    }
    const predLabel = CLASS_LABELS[predIdx];

    if (spec.hasAttention && outputs.attention) {
      const attRaw = Array.from(outputs.attention.data);
      const minA = Math.min(...attRaw);
      const maxA = Math.max(...attRaw);
      const span = maxA - minA + 1e-10;
      attentionMaps[spec.id] = attRaw.map((v) => Number(((v - minA) / span).toFixed(4)));
    }

    modelResults[spec.id] = {
      id: spec.id,
      display_name: spec.display_name,
      short_name: spec.short_name,
      architecture: spec.architecture,
      domain: spec.domain,
      predicted_class: predLabel,
      predicted_full_name: CLASS_FULL_NAMES[predLabel],
      confidence: Number(probs[predIdx].toFixed(4)),
      probabilities: {
        Normal: Number(probs[0].toFixed(4)),
        AFIB: Number(probs[1].toFixed(4)),
        AFLT: Number(probs[2].toFixed(4)),
      },
      latency_ms: Number(latencyMs.toFixed(2)),
      test_auc: spec.testAuc,
    };
  }

  // 3. AUC-weighted Ensembles
  const buildEnsemble = (ids, name) => {
    const avail = ids.filter((id) => modelResults[id]);
    if (!avail.length) return null;
    const weights = avail.map((id) => modelResults[id].test_auc);
    const wSum = weights.reduce((a, b) => a + b, 0);
    const agg = [0, 0, 0];
    avail.forEach((id, idx) => {
      const w = weights[idx] / wSum;
      CLASS_LABELS.forEach((cls, cIdx) => {
        agg[cIdx] += w * modelResults[id].probabilities[cls];
      });
    });
    let predIdx = 0;
    for (let i = 1; i < agg.length; i++) {
      if (agg[i] > agg[predIdx]) predIdx = i;
    }
    const predLabel = CLASS_LABELS[predIdx];
    const agree = avail.filter((id) => modelResults[id].predicted_class === predLabel).length;
    return {
      name,
      predicted_class: predLabel,
      predicted_full_name: CLASS_FULL_NAMES[predLabel],
      confidence: Number(agg[predIdx].toFixed(4)),
      probabilities: {
        Normal: Number(agg[0].toFixed(4)),
        AFIB: Number(agg[1].toFixed(4)),
        AFLT: Number(agg[2].toFixed(4)),
      },
      agreement: `${agree}/${avail.length}`,
      models_used: avail,
    };
  };

  const ensembles = {
    all_four: buildEnsemble(
      MODEL_SPECS.map((s) => s.id),
      '4-Model AUC-Weighted Ensemble'
    ),
    fft: buildEnsemble(['cnn_lstm_fftv2', 'resnet_attentive_fftv2'], 'FFT + Wavelet Ensemble'),
    no_fft: buildEnsemble(['cnn_lstm_no_fftv2', 'resnet_attentive_no_fftv2'], 'Time-Domain Ensemble'),
  };

  // 4. Clinical PQRST/HRV & FFT Spectrum
  const clinical = extractClinicalFeatures(noFft.leadII, noFft.leadV1, 100);
  const spectrum = computeFftSpectrum(leadII, leadV1, fs);
  const totalMs = performance.now() - tStart;

  return {
    source: sourceMeta,
    signal_info: {
      original_fs_hz: fs,
      resampled_fs_hz: 100,
      samples: TARGET_LEN,
      duration_sec: ecgInfo.duration_sec,
      leads_used: ecgInfo.leads_used,
      available_leads: ecgInfo.available_leads,
      warnings: ecgInfo.warnings || [],
    },
    waveforms: {
      lead_ii: Array.from(noFft.leadII, (v) => Number(v.toFixed(4))),
      lead_v1: Array.from(noFft.leadV1, (v) => Number(v.toFixed(4))),
      wavelet_db4_ii: Array.from(fftEnh.waveletDb4II, (v) => Number(v.toFixed(4))),
    },
    spectrum,
    clinical,
    inference: {
      models: modelResults,
      ensembles,
      attention_maps: attentionMaps,
    },
    total_pipeline_ms: Number(totalMs.toFixed(2)),
  };
}

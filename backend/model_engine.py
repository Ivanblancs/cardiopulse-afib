import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_LABELS = ["Normal", "AFIB", "AFLT"]
CLASS_FULL_NAMES = {
    "Normal": "Normal Sinus Rhythm",
    "AFIB": "Atrial Fibrillation",
    "AFLT": "Atrial Flutter",
}


class CNNLSTM(nn.Module):
    """Exact CNN-LSTM architecture from enhancedmodels.py (EnhancedModelsV2)."""

    def __init__(self, input_shape, num_classes=3):
        super().__init__()
        t, c = input_shape
        self.conv1 = nn.Conv1d(c, 64, kernel_size=5, padding="same")
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding="same")
        self.pool2 = nn.MaxPool1d(2)
        self.lstm1 = nn.LSTM(input_size=128, hidden_size=64, batch_first=True)
        self.lstm2 = nn.LSTM(input_size=64, hidden_size=32, batch_first=True)
        self.fc1 = nn.Linear(32, 64)
        self.drop = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = torch.relu(self.conv1(x))
        x = self.pool1(x)
        x = torch.relu(self.conv2(x))
        x = self.pool2(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]
        x = torch.relu(self.fc1(x))
        x = self.drop(x)
        return self.fc2(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=kernel_size // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.down = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(x)
        out = self.relu(out + identity)
        return out


class AttentionLayer(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.att = nn.Linear(feature_dim, 1)

    def forward(self, x):
        w = torch.softmax(self.att(x), dim=1)
        return (x * w).sum(dim=1), w.squeeze(-1)


class ResNetAttentive(nn.Module):
    """Exact ResNet-Attentive architecture from enhancedmodels.py (EnhancedModelsV2)."""

    def __init__(self, input_shape, num_classes=3):
        super().__init__()
        t, c = input_shape
        self.conv1 = nn.Conv1d(c, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(3, stride=2, padding=1)
        self.layer1 = self._make(64, 64, 2, stride=1)
        self.layer2 = self._make(64, 128, 2, stride=2)
        self.layer3 = self._make(128, 256, 2, stride=2)
        self.att = AttentionLayer(256)
        self.fc1 = nn.Linear(256, 64)
        self.drop = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def _make(self, in_ch, out_ch, blocks, stride):
        down = None
        if stride != 1 or in_ch != out_ch:
            down = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        layers = [ResidualBlock(in_ch, out_ch, stride=stride, downsample=down)]
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x, return_attention=False):
        x = x.permute(0, 2, 1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x.permute(0, 2, 1)
        x, att_weights = self.att(x)
        x = torch.relu(self.fc1(x))
        x = self.drop(x)
        logits = self.fc2(x)
        if return_attention:
            return logits, att_weights
        return logits


MODEL_SPECS = {
    "cnn_lstm_fftv2": {
        "display_name": "CNN-LSTM (FFT + Wavelet)",
        "short_name": "CNN-LSTM FFT",
        "architecture": "CNN-LSTM",
        "domain": "fft",
        "input_shape": (1000, 5),
        "cls": CNNLSTM,
        "checkpoint": "cnn_lstm_fftv2/cnn_lstm_fftv2.pt",
        "metrics": "cnn_lstm_fftv2/metrics.json",
        "report": "cnn_lstm_fftv2/classification_report.csv",
        "curves": "cnn_lstm_fftv2/train_val_curves.csv",
    },
    "cnn_lstm_no_fftv2": {
        "display_name": "CNN-LSTM (Time-Domain)",
        "short_name": "CNN-LSTM No-FFT",
        "architecture": "CNN-LSTM",
        "domain": "no_fft",
        "input_shape": (1000, 2),
        "cls": CNNLSTM,
        "checkpoint": "cnn_lstm_no_fftv2/cnn_lstm_no_fftv2.pt",
        "metrics": "cnn_lstm_no_fftv2/metrics.json",
        "report": "cnn_lstm_no_fftv2/classification_report.csv",
        "curves": "cnn_lstm_no_fftv2/train_val_curves.csv",
    },
    "resnet_attentive_fftv2": {
        "display_name": "ResNet-Attentive (FFT + Wavelet)",
        "short_name": "ResNet-Att FFT",
        "architecture": "ResNet-Attentive",
        "domain": "fft",
        "input_shape": (1000, 5),
        "cls": ResNetAttentive,
        "checkpoint": "resnet_attentive_fftv2/resnet_attentive_fftv2.pt",
        "metrics": "resnet_attentive_fftv2/metrics.json",
        "report": "resnet_attentive_fftv2/classification_report.csv",
        "curves": "resnet_attentive_fftv2/train_val_curves.csv",
    },
    "resnet_attentive_no_fftv2": {
        "display_name": "ResNet-Attentive (Time-Domain)",
        "short_name": "ResNet-Att No-FFT",
        "architecture": "ResNet-Attentive",
        "domain": "no_fft",
        "input_shape": (1000, 2),
        "cls": ResNetAttentive,
        "checkpoint": "resnet_attentive_no_fftv2/resnet_attentive_no_fftv2.pt",
        "metrics": "resnet_attentive_no_fftv2/metrics.json",
        "report": "resnet_attentive_no_fftv2/classification_report.csv",
        "curves": "resnet_attentive_no_fftv2/train_val_curves.csv",
    },
}


class ModelEngine:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.benchmarks = {}
        self.status = {}
        self._load_all()

    def _load_all(self):
        for key, spec in MODEL_SPECS.items():
            ckpt_path = os.path.join(self.models_dir, spec["checkpoint"])
            try:
                model = spec["cls"](spec["input_shape"], num_classes=3).to(self.device)
                state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                model.load_state_dict(state)
                model.eval()
                self.models[key] = model
                param_count = sum(p.numel() for p in model.parameters())
                size_mb = round(os.path.getsize(ckpt_path) / (1024 * 1024), 2)
                self.status[key] = {
                    "loaded": True,
                    "display_name": spec["display_name"],
                    "short_name": spec["short_name"],
                    "architecture": spec["architecture"],
                    "domain": spec["domain"],
                    "input_channels": spec["input_shape"][1],
                    "parameters": param_count,
                    "size_mb": size_mb,
                }
            except Exception as exc:
                self.status[key] = {
                    "loaded": False,
                    "display_name": spec["display_name"],
                    "error": str(exc),
                }

            # Load benchmark JSON, classification report, and curves
            self.benchmarks[key] = self._load_benchmark(key, spec)

    def _load_benchmark(self, key: str, spec: dict) -> dict:
        entry = {
            "id": key,
            "display_name": spec["display_name"],
            "short_name": spec["short_name"],
            "architecture": spec["architecture"],
            "domain": spec["domain"],
            "input_channels": spec["input_shape"][1],
            "metrics": {},
            "per_class": {},
            "curves": [],
        }
        metrics_path = os.path.join(self.models_dir, spec["metrics"])
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                entry["metrics"] = json.load(f)

        report_path = os.path.join(self.models_dir, spec["report"])
        if os.path.exists(report_path):
            df = pd.read_csv(report_path, index_col=0)
            for idx, cls_name in enumerate(CLASS_LABELS):
                col = str(idx)
                if col in df.columns:
                    entry["per_class"][cls_name] = {
                        "precision": round(float(df.loc["precision", col]), 4),
                        "recall": round(float(df.loc["recall", col]), 4),
                        "f1": round(float(df.loc["f1-score", col]), 4),
                        "support": int(round(float(df.loc["support", col]))),
                    }

        curves_path = os.path.join(self.models_dir, spec["curves"])
        if os.path.exists(curves_path):
            cdf = pd.read_csv(curves_path)
            entry["curves"] = [
                {
                    "epoch": int(row["epoch"]),
                    "train_loss": round(float(row["train_loss"]), 4),
                    "val_loss": round(float(row["val_loss"]), 4),
                    "val_acc": round(float(row["val_acc"]), 4),
                    "epoch_time_sec": round(float(row["epoch_time_sec"]), 2),
                }
                for _, row in cdf.iterrows()
            ]
        return entry

    def _get_auc_weight(self, key: str) -> float:
        return float(self.benchmarks.get(key, {}).get("metrics", {}).get("auc_weighted", 0.99))

    def predict_all(self, x_fft: np.ndarray, x_no_fft: np.ndarray) -> dict:
        """Runs all 4 EnhancedModelsV2 checkpoints and returns per-model + ensemble verdicts."""
        t_fft = torch.tensor(x_fft, dtype=torch.float32, device=self.device).unsqueeze(0)
        t_no_fft = torch.tensor(x_no_fft, dtype=torch.float32, device=self.device).unsqueeze(0)

        results = {}
        attention_maps = {}

        with torch.no_grad():
            for key, spec in MODEL_SPECS.items():
                model = self.models.get(key)
                if model is None:
                    continue
                inp = t_fft if spec["domain"] == "fft" else t_no_fft
                t0 = time.perf_counter()
                if spec["architecture"] == "ResNet-Attentive":
                    logits, att_w = model(inp, return_attention=True)
                    att_np = att_w.squeeze(0).cpu().numpy()
                    # Normalize attention 0..1 for visualization across the 10s ECG strip
                    att_norm = (att_np - att_np.min()) / (att_np.max() - att_np.min() + 1e-10)
                    attention_maps[key] = [round(float(v), 4) for v in att_norm]
                else:
                    logits = model(inp)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                pred_idx = int(np.argmax(probs))
                pred_label = CLASS_LABELS[pred_idx]

                results[key] = {
                    "id": key,
                    "display_name": spec["display_name"],
                    "short_name": spec["short_name"],
                    "architecture": spec["architecture"],
                    "domain": spec["domain"],
                    "predicted_class": pred_label,
                    "predicted_full_name": CLASS_FULL_NAMES[pred_label],
                    "confidence": round(float(probs[pred_idx]), 4),
                    "probabilities": {
                        CLASS_LABELS[i]: round(float(probs[i]), 4) for i in range(len(CLASS_LABELS))
                    },
                    "latency_ms": round(latency_ms, 2),
                    "test_auc": round(self._get_auc_weight(key), 4),
                }

        def build_ensemble(keys: list, title: str):
            available = [k for k in keys if k in results]
            if not available:
                return None
            weights = np.array([self._get_auc_weight(k) for k in available], dtype=np.float64)
            weights = weights / np.sum(weights)
            agg = np.zeros(len(CLASS_LABELS), dtype=np.float64)
            for w, k in zip(weights, available):
                for i, cls_name in enumerate(CLASS_LABELS):
                    agg[i] += w * results[k]["probabilities"][cls_name]
            pred_idx = int(np.argmax(agg))
            pred_label = CLASS_LABELS[pred_idx]
            agree = sum(1 for k in available if results[k]["predicted_class"] == pred_label)
            return {
                "name": title,
                "predicted_class": pred_label,
                "predicted_full_name": CLASS_FULL_NAMES[pred_label],
                "confidence": round(float(agg[pred_idx]), 4),
                "probabilities": {
                    CLASS_LABELS[i]: round(float(agg[i]), 4) for i in range(len(CLASS_LABELS))
                },
                "agreement": f"{agree}/{len(available)}",
                "models_used": available,
            }

        ensembles = {
            "all_four": build_ensemble(list(MODEL_SPECS.keys()), "4-Model AUC-Weighted Ensemble"),
            "fft": build_ensemble(["cnn_lstm_fftv2", "resnet_attentive_fftv2"], "FFT + Wavelet Ensemble"),
            "no_fft": build_ensemble(["cnn_lstm_no_fftv2", "resnet_attentive_no_fftv2"], "Time-Domain Ensemble"),
        }

        return {
            "models": results,
            "ensembles": ensembles,
            "attention_maps": attention_maps,
        }

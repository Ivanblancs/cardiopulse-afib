import io
import ipaddress
import os
import socket
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from model_engine import ModelEngine
from preprocessing import (
    compute_fft_spectrum,
    extract_clinical_features,
    load_ecg_from_csv,
    load_ecg_from_wfdb,
    preprocess_fft_enhanced,
    preprocess_non_fft,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
THESIS_PDF_PATH = os.path.join(DOCS_DIR, "thesis.pdf")
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")
CORS(app)

engine = ModelEngine(MODELS_DIR)

SAMPLE_CATALOG = []
LABEL_MAP = {
    "normal": ("Normal", "Normal Sinus Rhythm"),
    "afib": ("AFIB", "Atrial Fibrillation"),
    "aflt": ("AFLT", "Atrial Flutter"),
}


def build_sample_catalog():
    items = []
    for folder in ("normal", "afib", "aflt"):
        folder_path = os.path.join(SAMPLES_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        short_lbl, full_lbl = LABEL_MAP[folder]
        for fn in sorted(os.listdir(folder_path)):
            if fn.endswith(".dat"):
                base = os.path.splitext(fn)[0]
                dat_path = os.path.join(folder_path, f"{base}.dat")
                hea_path = os.path.join(folder_path, f"{base}.hea")
                if os.path.exists(hea_path):
                    sample_id = f"{folder}_{base}"
                    items.append(
                        {
                            "id": sample_id,
                            "record_name": base,
                            "ground_truth": short_lbl,
                            "ground_truth_full": full_lbl,
                            "dataset": "PTB-XL (100 Hz)",
                            "dat_filename": f"{base}.dat",
                            "hea_filename": f"{base}.hea",
                            "dat_size_bytes": os.path.getsize(dat_path),
                            "hea_size_bytes": os.path.getsize(hea_path),
                            "path": os.path.join(folder_path, base),
                        }
                    )
    return items


SAMPLE_CATALOG = build_sample_catalog()
SAMPLE_INDEX = {item["id"]: item for item in SAMPLE_CATALOG}

EXTERNAL_ECG_PRESETS = [
    {
        "id": "physionet_ptbxl_00001",
        "title": "PTB-XL Record 00001_lr",
        "database": "PhysioNet PTB-XL (v1.0.3)",
        "database_url": "https://physionet.org/content/ptb-xl/1.0.3/",
        "expected_rhythm": "Normal",
        "sampling_rate_hz": 100,
        "size_label": "24 KB",
        "start_sec": 0,
        "dat_url": "https://physionet.org/files/ptb-xl/1.0.3/records100/00000/00001_lr.dat",
        "hea_url": "https://physionet.org/files/ptb-xl/1.0.3/records100/00000/00001_lr.hea",
        "notes": "12-lead clinical ECG (Normal Sinus Rhythm, validated by human cardiologist).",
    },
    {
        "id": "physionet_ptbxl_00152",
        "title": "PTB-XL Record 00152_lr",
        "database": "PhysioNet PTB-XL (v1.0.3)",
        "database_url": "https://physionet.org/content/ptb-xl/1.0.3/",
        "expected_rhythm": "AFIB",
        "sampling_rate_hz": 100,
        "size_label": "24 KB",
        "start_sec": 0,
        "dat_url": "https://physionet.org/files/ptb-xl/1.0.3/records100/00000/00152_lr.dat",
        "hea_url": "https://physionet.org/files/ptb-xl/1.0.3/records100/00000/00152_lr.hea",
        "notes": "12-lead clinical ECG with Atrial Fibrillation from PhysioNet.",
    },
    {
        "id": "physionet_ptbxl_00018",
        "title": "PTB-XL Record 00018_lr",
        "database": "PhysioNet PTB-XL (v1.0.3)",
        "database_url": "https://physionet.org/content/ptb-xl/1.0.3/",
        "expected_rhythm": "AFLT",
        "sampling_rate_hz": 100,
        "size_label": "24 KB",
        "start_sec": 0,
        "dat_url": "https://physionet.org/files/ptb-xl/1.0.3/records100/00000/00018_lr.dat",
        "hea_url": "https://physionet.org/files/ptb-xl/1.0.3/records100/00000/00018_lr.hea",
        "notes": "12-lead clinical ECG with Atrial Flutter from PhysioNet.",
    },
    {
        "id": "physionet_mitdb_100",
        "title": "MIT-BIH Record 100",
        "database": "MIT-BIH Arrhythmia (mitdb)",
        "database_url": "https://physionet.org/content/mitdb/1.0.0/",
        "expected_rhythm": "Normal",
        "sampling_rate_hz": 360,
        "size_label": "1.9 MB",
        "start_sec": 0,
        "dat_url": "https://physionet.org/files/mitdb/1.0.0/100.dat",
        "hea_url": "https://physionet.org/files/mitdb/1.0.0/100.hea",
        "notes": "Classic 360 Hz Holter recording (MLII + V5), auto-resampled to 100 Hz (first 10s).",
    },
    {
        "id": "physionet_mitdb_201",
        "title": "MIT-BIH Record 201",
        "database": "MIT-BIH Arrhythmia (mitdb)",
        "database_url": "https://physionet.org/content/mitdb/1.0.0/",
        "expected_rhythm": "AFIB",
        "sampling_rate_hz": 360,
        "size_label": "1.9 MB",
        "start_sec": 10,
        "dat_url": "https://physionet.org/files/mitdb/1.0.0/201.dat",
        "hea_url": "https://physionet.org/files/mitdb/1.0.0/201.hea",
        "notes": "360 Hz Holter recording (MLII + V1) containing Atrial Fibrillation episodes.",
    },
    {
        "id": "physionet_mitdb_202",
        "title": "MIT-BIH Record 202",
        "database": "MIT-BIH Arrhythmia (mitdb)",
        "database_url": "https://physionet.org/content/mitdb/1.0.0/",
        "expected_rhythm": "AFIB",
        "sampling_rate_hz": 360,
        "size_label": "1.9 MB",
        "start_sec": 1200,
        "dat_url": "https://physionet.org/files/mitdb/1.0.0/202.dat",
        "hea_url": "https://physionet.org/files/mitdb/1.0.0/202.hea",
        "notes": "360 Hz Holter recording (MLII + V1) with atrial fibrillation / flutter episodes (20:00 window).",
    },
]

EXTERNAL_DATABASES = [
    {
        "id": "ptbxl",
        "name": "PTB-XL, a Large Publicly Available Electrocardiography Dataset (v1.0.3)",
        "badge": "Primary Thesis Dataset",
        "leads": "12-lead (includes II & V1)",
        "fs": "100 Hz & 500 Hz · 10s",
        "format": "WFDB (.dat + .hea)",
        "url": "https://physionet.org/content/ptb-xl/1.0.3/",
        "files_url": "https://physionet.org/files/ptb-xl/1.0.3/records100/00000/",
        "doi": "https://doi.org/10.13026/kfzx-aw45",
        "description": "21,799 clinical 12-lead ECG recordings from 18,869 patients, annotated by cardiologists (NORM, AFIB, AFLT, etc.). Directly matches this thesis's training format.",
        "citation": "Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset. Scientific Data, 7, 154. https://doi.org/10.1038/s41597-020-0495-6",
    },
    {
        "id": "mitdb",
        "name": "MIT-BIH Arrhythmia Database (mitdb v1.0.0)",
        "badge": "Arrhythmia Benchmark",
        "leads": "2-lead (MLII + V1 / V5)",
        "fs": "360 Hz · 30 min (auto-sliced to 10s)",
        "format": "WFDB (.dat + .hea)",
        "url": "https://physionet.org/content/mitdb/1.0.0/",
        "files_url": "https://physionet.org/files/mitdb/1.0.0/",
        "doi": "https://doi.org/10.13026/C2F305",
        "description": "48 half-hour ambulatory two-channel ECG recordings. Try records 100 (Normal), 201 (AFIB), or 202 (AFIB/AFLT) — MLII is auto-mapped to Lead II and resampled to 100 Hz.",
        "citation": "Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 20(3), 45–50. https://doi.org/10.1109/51.932724",
    },
    {
        "id": "afdb",
        "name": "MIT-BIH Atrial Fibrillation Database (afdb v1.0.0)",
        "badge": "AFIB Focused",
        "leads": "2-lead (ECG1 + ECG2)",
        "fs": "250 Hz · 10 hr (auto-sliced to 10s)",
        "format": "WFDB (.dat + .hea)",
        "url": "https://physionet.org/content/afdb/1.0.0/",
        "files_url": "https://physionet.org/files/afdb/1.0.0/",
        "doi": "https://doi.org/10.13026/C2MW2D",
        "description": "25 long-term human ECG recordings of subjects with mostly paroxysmal atrial fibrillation. Great for testing out-of-distribution AFIB generalization.",
        "citation": "Moody, G. B., & Mark, R. G. (1983). A new method for detecting atrial fibrillation using R-R intervals. Computers in Cardiology, 10, 227–230. PhysioNet: https://doi.org/10.13026/C2MW2D",
    },
    {
        "id": "nsrdb",
        "name": "MIT-BIH Normal Sinus Rhythm Database (nsrdb v1.0.0)",
        "badge": "Normal Baseline",
        "leads": "2-lead (ECG1 + ECG2)",
        "fs": "128 Hz · Long-term (auto-sliced to 10s)",
        "format": "WFDB (.dat + .hea)",
        "url": "https://physionet.org/content/nsrdb/1.0.0/",
        "files_url": "https://physionet.org/files/nsrdb/1.0.0/",
        "doi": "https://doi.org/10.13026/C2NK5R",
        "description": "18 long-term ECG recordings from subjects with no significant arrhythmias — ideal for verifying low false-positive rates on normal sinus rhythms.",
        "citation": "Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet. Circulation, 101(23), e215–e220. https://doi.org/10.13026/C2NK5R",
    },
    {
        "id": "ptbdb",
        "name": "PTB Diagnostic ECG Database (ptbdb v1.0.0)",
        "badge": "High-Res 12-Lead",
        "leads": "15-lead (includes II & V1)",
        "fs": "1,000 Hz (auto-resampled to 100 Hz)",
        "format": "WFDB (.dat + .hea)",
        "url": "https://physionet.org/content/ptbdb/1.0.0/",
        "files_url": "https://physionet.org/files/ptbdb/1.0.0/",
        "doi": "https://doi.org/10.13026/C28C71",
        "description": "549 high-resolution 15-lead ECG records from 290 subjects collected at the Physikalisch-Technische Bundesanstalt (healthy controls and diverse cardiac conditions).",
        "citation": "Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. Biomedizinische Technik, 40(s1), 317–318. https://doi.org/10.13026/C28C71",
    },
    {
        "id": "physionet_main",
        "name": "PhysioNet WFDB Open-Access Repository",
        "badge": "Platform Citation",
        "leads": "Multi-lead / Single-lead",
        "fs": "Various (auto-resampled to 100 Hz)",
        "format": "WFDB (.dat + .hea)",
        "url": "https://physionet.org/about/database/",
        "files_url": "https://physionet.org/content/?topic=ecg",
        "doi": "https://doi.org/10.1161/01.CIR.101.23.e215",
        "description": "The primary open-access research repository hosting hundreds of peer-reviewed clinical ECG databases in standard WFDB (.dat + .hea) format.",
        "citation": "Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation, 101(23), e215–e220.",
    },
]


def _validate_public_url(url: str) -> str:
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Only valid http:// or https:// URLs are allowed.")
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError("Localhost URLs are not allowed for remote fetching.")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise ValueError("Private or internal network URLs are not permitted.")
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{host}': {exc}")
    return url.strip()


def _download_remote_bytes(url: str, max_bytes: int = 15 * 1024 * 1024, timeout: int = 20) -> bytes:
    safe_url = _validate_public_url(url)
    req = urllib.request.Request(
        safe_url,
        headers={"User-Agent": "CardioPulseAFIB/1.0 (Academic Thesis ECG Tool)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        chunks = []
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Remote file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).")
            chunks.append(chunk)
        return b"".join(chunks)


def run_full_analysis(ecg_info: dict, source_meta: dict) -> dict:
    t0 = time.perf_counter()
    raw_signal = ecg_info["signal"]
    fs = ecg_info["fs"]

    x_no_fft = preprocess_non_fft(raw_signal, original_fs=fs)
    x_fft = preprocess_fft_enhanced(raw_signal, original_fs=fs)

    inference = engine.predict_all(x_fft=x_fft, x_no_fft=x_no_fft)
    clinical = extract_clinical_features(x_no_fft[:, 0], x_no_fft[:, 1], fs=100)
    spectrum = compute_fft_spectrum(raw_signal, original_fs=fs)

    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "source": source_meta,
        "signal_info": {
            "original_fs_hz": fs,
            "resampled_fs_hz": 100,
            "samples": 1000,
            "duration_sec": ecg_info["duration_sec"],
            "leads_used": ecg_info["leads_used"],
            "available_leads": ecg_info["available_leads"],
            "warnings": ecg_info["warnings"],
        },
        "waveforms": {
            "lead_ii": [round(float(v), 4) for v in x_no_fft[:, 0]],
            "lead_v1": [round(float(v), 4) for v in x_no_fft[:, 1]],
            "wavelet_db4_ii": [round(float(v), 4) for v in x_fft[:, 4]],
        },
        "spectrum": spectrum,
        "clinical": clinical,
        "inference": inference,
        "total_pipeline_ms": round(total_ms, 2),
    }


@app.route("/api/health", methods=["GET"])
def health():
    thesis_exists = os.path.exists(THESIS_PDF_PATH)
    return jsonify(
        {
            "status": "ok",
            "device": str(engine.device),
            "models_loaded": sum(1 for m in engine.status.values() if m.get("loaded")),
            "models": engine.status,
            "sample_count": len(SAMPLE_CATALOG),
            "thesis_paper": {
                "available": thesis_exists,
                "size_mb": round(os.path.getsize(THESIS_PDF_PATH) / (1024 * 1024), 2) if thesis_exists else 0,
                "url": "/api/thesis-paper",
                "download_url": "/api/thesis-paper?download=true",
            },
        }
    )


@app.route("/api/thesis-paper", methods=["GET"])
def serve_thesis_paper():
    if not os.path.exists(THESIS_PDF_PATH):
        return jsonify({"error": "Thesis PDF not found."}), 404
    as_attachment = request.args.get("download", "false").lower() == "true"
    return send_file(
        THESIS_PDF_PATH,
        mimetype="application/pdf",
        as_attachment=as_attachment,
        download_name="Comparative_Analysis_CNN-LSTM_ResNet-Attentive_AFIB_FFT_Thesis_2025.pdf",
        conditional=True,
    )


@app.route("/api/benchmarks", methods=["GET"])
def benchmarks():
    return jsonify({"models": list(engine.benchmarks.values())})


@app.route("/api/samples", methods=["GET"])
def list_samples():
    public_samples = [
        {k: v for k, v in item.items() if k != "path"} for item in SAMPLE_CATALOG
    ]
    return jsonify({"samples": public_samples})


@app.route("/api/samples/<sample_id>/file/<ext>", methods=["GET"])
def download_sample_file(sample_id: str, ext: str):
    sample = SAMPLE_INDEX.get(sample_id)
    if not sample or ext not in ("dat", "hea"):
        return jsonify({"error": "Sample file not found."}), 404
    file_path = f"{sample['path']}.{ext}"
    if not os.path.exists(file_path):
        return jsonify({"error": "File missing on disk."}), 404
    as_attachment = request.args.get("download", "true").lower() != "false"
    mimetype = "text/plain" if ext == "hea" else "application/octet-stream"
    return send_file(
        file_path,
        mimetype=mimetype,
        as_attachment=as_attachment,
        download_name=f"{sample['record_name']}.{ext}",
    )


@app.route("/api/samples/<sample_id>/preview", methods=["GET"])
def preview_sample_files(sample_id: str):
    sample = SAMPLE_INDEX.get(sample_id)
    if not sample:
        return jsonify({"error": f"Sample '{sample_id}' not found."}), 404
    hea_path = f"{sample['path']}.hea"
    dat_path = f"{sample['path']}.dat"
    with open(hea_path, "r", encoding="utf-8", errors="ignore") as f:
        hea_text = f.read()
    with open(dat_path, "rb") as f:
        head_bytes = f.read(64)
    hex_preview = " ".join(f"{b:02X}" for b in head_bytes)
    return jsonify(
        {
            "id": sample["id"],
            "record_name": sample["record_name"],
            "ground_truth": sample["ground_truth"],
            "dat_filename": sample["dat_filename"],
            "dat_size_bytes": sample["dat_size_bytes"],
            "dat_hex_preview": hex_preview,
            "hea_filename": sample["hea_filename"],
            "hea_size_bytes": sample["hea_size_bytes"],
            "hea_content": hea_text,
        }
    )


@app.route("/api/samples/<sample_id>/zip", methods=["GET"])
def download_sample_zip(sample_id: str):
    sample = SAMPLE_INDEX.get(sample_id)
    if not sample:
        return jsonify({"error": "Sample not found."}), 404
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(f"{sample['path']}.dat", arcname=sample["dat_filename"])
        zf.write(f"{sample['path']}.hea", arcname=sample["hea_filename"])
    buf.seek(0)
    return send_file(
        buf,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"{sample['record_name']}_{sample['ground_truth']}_wfdb.zip",
    )


@app.route("/api/samples/download-all", methods=["GET"])
def download_all_samples_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for sample in SAMPLE_CATALOG:
            folder = sample["ground_truth"].lower()
            zf.write(f"{sample['path']}.dat", arcname=f"{folder}/{sample['dat_filename']}")
            zf.write(f"{sample['path']}.hea", arcname=f"{folder}/{sample['hea_filename']}")
    buf.seek(0)
    return send_file(
        buf,
        mimetype="application/zip",
        as_attachment=True,
        download_name="ptbxl_sample_ecg_files.zip",
    )


@app.route("/api/predict/sample/<sample_id>", methods=["POST"])
def predict_sample(sample_id: str):
    sample = SAMPLE_INDEX.get(sample_id)
    if not sample:
        return jsonify({"error": f"Sample '{sample_id}' not found."}), 404
    try:
        ecg_info = load_ecg_from_wfdb(sample["path"])
        payload = run_full_analysis(
            ecg_info,
            source_meta={
                "type": "sample",
                "id": sample["id"],
                "name": sample["record_name"],
                "ground_truth": sample["ground_truth"],
                "ground_truth_full": sample["ground_truth_full"],
                "dataset": sample["dataset"],
            },
        )
        return jsonify(payload)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/predict/upload", methods=["POST"])
def predict_upload():
    try:
        files = request.files.getlist("files")
        if not files:
            single = request.files.get("file")
            if single:
                files = [single]
                hea = request.files.get("heaFile")
                if hea:
                    files.append(hea)

        if not files:
            return jsonify({"error": "No ECG files uploaded. Upload a .dat + .hea WFDB pair or a .csv file."}), 400

        by_ext = {}
        for f in files:
            if not f or not f.filename:
                continue
            fname = secure_filename(f.filename)
            ext = os.path.splitext(fname)[1].lower()
            by_ext[ext] = (fname, f.read())

        if ".dat" in by_ext:
            if ".hea" not in by_ext:
                return jsonify({"error": "WFDB .dat file requires its matching .hea header file."}), 400
            dat_name, dat_bytes = by_ext[".dat"]
            hea_name, hea_bytes = by_ext[".hea"]
            base_name = os.path.splitext(dat_name)[0]
            with tempfile.TemporaryDirectory() as tmpdir:
                with open(os.path.join(tmpdir, f"{base_name}.dat"), "wb") as f_dat:
                    f_dat.write(dat_bytes)
                with open(os.path.join(tmpdir, f"{base_name}.hea"), "wb") as f_hea:
                    f_hea.write(hea_bytes)
                ecg_info = load_ecg_from_wfdb(os.path.join(tmpdir, base_name))
            payload = run_full_analysis(
                ecg_info,
                source_meta={
                    "type": "upload_wfdb",
                    "name": f"{dat_name} + {hea_name}",
                    "ground_truth": None,
                },
            )
            return jsonify(payload)

        if ".csv" in by_ext:
            csv_name, csv_bytes = by_ext[".csv"]
            fs = float(request.form.get("fs", 100.0))
            ecg_info = load_ecg_from_csv(csv_bytes, fs=fs)
            payload = run_full_analysis(
                ecg_info,
                source_meta={
                    "type": "upload_csv",
                    "name": csv_name,
                    "ground_truth": None,
                },
            )
            return jsonify(payload)

        return jsonify({"error": "Unsupported file type. Please upload WFDB (.dat + .hea) or .csv files."}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/external-sources", methods=["GET"])
def external_sources():
    return jsonify(
        {
            "presets": EXTERNAL_ECG_PRESETS,
            "databases": EXTERNAL_DATABASES,
        }
    )


@app.route("/api/predict/url", methods=["POST"])
def predict_from_url():
    """Fetches remote .dat and .hea WFDB files from a public URL (e.g. PhysioNet) and runs inference."""
    try:
        body = request.get_json(silent=True) or {}
        dat_url = (body.get("dat_url") or "").strip()
        hea_url = (body.get("hea_url") or "").strip()
        base_url = (body.get("url") or "").strip()
        start_sec = float(body.get("start_sec", 0.0) or 0.0)
        label_hint = body.get("expected_rhythm") or None
        source_title = body.get("title") or None

        # Allow pasting a single URL (.dat, .hea, or bare record base URL)
        if base_url and not (dat_url and hea_url):
            clean = base_url.split("?")[0]
            if clean.endswith(".dat"):
                dat_url = base_url
                hea_url = base_url[:-4] + ".hea"
            elif clean.endswith(".hea"):
                hea_url = base_url
                dat_url = base_url[:-4] + ".dat"
            else:
                dat_url = base_url + ".dat"
                hea_url = base_url + ".hea"
        elif dat_url and not hea_url and dat_url.split("?")[0].endswith(".dat"):
            hea_url = dat_url[:-4] + ".hea"
        elif hea_url and not dat_url and hea_url.split("?")[0].endswith(".hea"):
            dat_url = hea_url[:-4] + ".dat"

        if not dat_url or not hea_url:
            return jsonify(
                {"error": "Please provide both a .dat URL and a .hea URL (or a single PhysioNet record URL)."}
            ), 400

        hea_bytes = _download_remote_bytes(hea_url, max_bytes=1 * 1024 * 1024)
        dat_bytes = _download_remote_bytes(dat_url, max_bytes=15 * 1024 * 1024)

        dat_name = secure_filename(os.path.basename(urllib.parse.urlparse(dat_url).path)) or "remote.dat"
        hea_name = secure_filename(os.path.basename(urllib.parse.urlparse(hea_url).path)) or "remote.hea"
        base_name = os.path.splitext(dat_name)[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, f"{base_name}.dat"), "wb") as f_dat:
                f_dat.write(dat_bytes)
            with open(os.path.join(tmpdir, f"{base_name}.hea"), "wb") as f_hea:
                f_hea.write(hea_bytes)
            ecg_info = load_ecg_from_wfdb(os.path.join(tmpdir, base_name), start_sec=start_sec)

        payload = run_full_analysis(
            ecg_info,
            source_meta={
                "type": "remote_url",
                "name": source_title or f"{dat_name} + {hea_name}",
                "dat_url": dat_url,
                "hea_url": hea_url,
                "ground_truth": label_hint,
                "ground_truth_full": LABEL_MAP.get(label_hint.lower(), (label_hint, label_hint))[1]
                if isinstance(label_hint, str) and label_hint.lower() in LABEL_MAP
                else None,
            },
        )
        return jsonify(payload)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    if os.path.isdir(FRONTEND_DIST):
        target = os.path.join(FRONTEND_DIST, path)
        if path and os.path.exists(target) and os.path.isfile(target):
            return send_from_directory(FRONTEND_DIST, path)
        index_file = os.path.join(FRONTEND_DIST, "index.html")
        if os.path.exists(index_file):
            return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify({"message": "AFIB Thesis API is running. Build frontend or open Vite dev server."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[INFO] Starting AFIB Thesis WebApp API on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)

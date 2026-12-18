"""NEUROVOICE REST API — FastAPI backend replacing the Streamlit app.

Same underlying pipeline, models, and honesty caveats as app.py (dataset
picker, manual entry, live microphone, SHAP explainability) — just exposed
as a JSON API for a custom frontend instead of rendered directly by
Streamlit. Nothing about the model/data/validation logic changes; this is
purely a different presentation layer.
"""
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import av
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import load_dataset, clean_dataset, TARGET_COL
from src.explain import make_explainer, shap_values_for

RESULTS_DIR = PROJECT_ROOT / "results"
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="NEUROVOICE API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load artifacts once at startup (equivalent to Streamlit's @st.cache_resource)
# ---------------------------------------------------------------------------
with open(RESULTS_DIR / "final_config.json") as f:
    MAIN_CONFIG = json.load(f)
MAIN_SCALER = joblib.load(RESULTS_DIR / "final_scaler.pkl")
MAIN_MODELS = {key: joblib.load(RESULTS_DIR / meta["file"]) for key, meta in MAIN_CONFIG["models"].items()}
ALL_COLS = list(MAIN_SCALER.feature_names_in_)
DF = clean_dataset(load_dataset())

LIVE_MIC_PATH = RESULTS_DIR / "live_mic_config.json"
if LIVE_MIC_PATH.exists():
    with open(LIVE_MIC_PATH) as f:
        LIVE_MIC_CONFIG = json.load(f)
    LIVE_MIC_MODEL = joblib.load(RESULTS_DIR / "live_mic_model.pkl")
    LIVE_MIC_SCALER = joblib.load(RESULTS_DIR / "live_mic_scaler.pkl")
else:
    LIVE_MIC_CONFIG = LIVE_MIC_MODEL = LIVE_MIC_SCALER = None

_shap_cache = {}


def decode_browser_audio(data: bytes):
    """Decode audio recorded by the browser's MediaRecorder (WebM/Opus, or
    whatever container the browser chose) via PyAV, which bundles its own
    FFmpeg and doesn't depend on soundfile/libsndfile understanding the
    container. Returns (samples: float32 mono ndarray, sample_rate: int)."""
    container = av.open(io.BytesIO(data))
    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="s16", layout="mono", rate=stream.rate or 48000)
    chunks = []
    sr = None
    for frame in container.decode(stream):
        frame.pts = None
        resampled = resampler.resample(frame)
        if not isinstance(resampled, list):
            resampled = [resampled]
        for rframe in resampled:
            if rframe is None:
                continue
            chunks.append(rframe.to_ndarray())
            sr = rframe.sample_rate
    container.close()
    if not chunks:
        raise ValueError("no audio frames could be decoded from this recording")
    samples = np.concatenate(chunks, axis=1).flatten().astype(np.float32) / 32768.0
    return samples, sr


def background_for(scaler, all_cols, features, n=80, seed=42):
    bg_raw = DF[all_cols].sample(min(n, len(DF)), random_state=seed)
    return pd.DataFrame(scaler.transform(bg_raw), columns=all_cols)[features]


def explain_single(model, features, X_scaled_selected, background_df):
    explainer = make_explainer(model, background_df)
    sv = shap_values_for(explainer, X_scaled_selected)[0]
    shap_df = pd.DataFrame({"feature": features, "shap_value": np.array(sv).flatten()}) \
        .sort_values("shap_value", key=abs, ascending=False).head(15)
    return [{"feature": r.feature, "shap_value": float(r.shap_value)} for r in shap_df.itertuples()]


# Precomputed once at startup: typical (median) raw value for each feature,
# split by true class -- used to phrase SHAP contributions in plain language
# ("this patient's X is close to the typical PD value") instead of just
# showing an abstract SHAP number.
_HEALTHY_MEDIAN = DF[DF[TARGET_COL] == 0][ALL_COLS].median()
_PD_MEDIAN = DF[DF[TARGET_COL] == 1][ALL_COLS].median()
_RANK_WORDS = ["the single strongest factor", "a major factor", "a notable factor",
               "a contributing factor", "a minor factor"]


def narrative_for(shap_contrib, raw_row, top_n=5):
    """shap_contrib: output of explain_single (sorted by |shap| desc).
    raw_row: pandas Series of this patient's RAW (unscaled) feature values,
    indexed by feature name -- must contain every feature named in shap_contrib.
    Returns plain-language sentences for the top_n contributing features,
    skipping non-acoustic housekeeping features (e.g. 'gender') where a
    Healthy-vs-PD "typical value" comparison isn't meaningful."""
    sentences = []
    rank = 0
    for item in shap_contrib:
        if rank >= top_n:
            break
        feat = item["feature"]
        if feat == "gender" or feat not in _HEALTHY_MEDIAN.index:
            continue
        value = float(raw_row[feat])
        healthy_med = float(_HEALTHY_MEDIAN[feat])
        pd_med = float(_PD_MEDIAN[feat])
        span = pd_med - healthy_med
        push = "PD" if item["shap_value"] > 0 else "Healthy"

        if abs(span) < 1e-12:
            sentence = (f"“{feat}” is measured at {value:.4f} for this recording. "
                        f"Typical Healthy and PD values are nearly identical for this feature, so its "
                        f"influence here comes from a subtle difference the model picked up, not a large shift.")
        else:
            pct = (value - healthy_med) / span * 100
            pct_clamped = max(0, min(100, pct))
            if pct_clamped >= 65:
                closeness = f"close to the typical PD value ({pd_med:.4f})"
            elif pct_clamped <= 35:
                closeness = f"close to the typical Healthy value ({healthy_med:.4f})"
            else:
                closeness = f"roughly midway between the typical Healthy ({healthy_med:.4f}) and PD ({pd_med:.4f}) values"
            sentence = (f"“{feat}” is measured at {value:.4f} for this recording — {closeness}. "
                        f"This makes it {_RANK_WORDS[min(rank, len(_RANK_WORDS)-1)]} pushing the prediction "
                        f"toward {push}.")
        sentences.append({"feature": feat, "sentence": sentence, "pushes_toward": push})
        rank += 1
    return sentences


# ---------------------------------------------------------------------------
# Config / metadata endpoints
# ---------------------------------------------------------------------------
@app.get("/api/models")
def get_models():
    return MAIN_CONFIG["models"]


@app.get("/api/live-mic/config")
def get_live_mic_config():
    if LIVE_MIC_CONFIG is None:
        raise HTTPException(404, "No live-mic model found. Run `python -m src.train_live_mic_model` first.")
    return LIVE_MIC_CONFIG


@app.get("/api/dataset/samples")
def get_samples(label: str = "all"):
    if label == "pd":
        idx = DF.index[DF[TARGET_COL] == 1]
    elif label == "healthy":
        idx = DF.index[DF[TARGET_COL] == 0]
    else:
        idx = DF.index
    return [{"index": int(i), "true_label": "PD" if DF.loc[i, TARGET_COL] == 1 else "Healthy"} for i in idx]


@app.get("/api/dataset/manual-defaults")
def manual_defaults(model_key: str = "stacking"):
    if model_key not in MAIN_CONFIG["models"]:
        raise HTTPException(404, f"Unknown model_key '{model_key}'")
    features = MAIN_CONFIG["models"][model_key]["features"][:15]
    medians = DF[ALL_COLS].median()
    return {"features": [{"name": f, "default": float(medians[f])} for f in features]}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
@app.get("/api/predict/sample/{idx}")
def predict_sample(idx: int, model_key: str = "stacking"):
    if model_key not in MAIN_MODELS:
        raise HTTPException(404, f"Unknown model_key '{model_key}'")
    if idx not in DF.index:
        raise HTTPException(404, f"No sample at row {idx}")

    model = MAIN_MODELS[model_key]
    meta = MAIN_CONFIG["models"][model_key]
    features = meta["features"]
    true_label = int(DF.loc[idx, TARGET_COL])

    full_row = DF.loc[idx, ALL_COLS]
    X_scaled_full = MAIN_SCALER.transform(pd.DataFrame([full_row.values], columns=ALL_COLS))[0]
    X_scaled_selected = pd.DataFrame([X_scaled_full], columns=ALL_COLS)[features]

    pred = int(model.predict(X_scaled_selected)[0])
    proba = model.predict_proba(X_scaled_selected)[0] if hasattr(model, "predict_proba") else None
    bg = background_for(MAIN_SCALER, ALL_COLS, features)
    shap_contrib = explain_single(model, features, X_scaled_selected, bg)

    return {
        "prediction": "PD" if pred == 1 else "Healthy",
        "pd_probability": float(proba[1]) if proba is not None else None,
        "true_label": "PD" if true_label == 1 else "Healthy",
        "correct": (pred == true_label),
        "shap": shap_contrib,
        "narrative": narrative_for(shap_contrib, full_row),
        "is_training_data_warning": True,
    }


@app.post("/api/predict/manual")
def predict_manual(payload: dict):
    model_key = payload.get("model_key", "stacking")
    overrides = payload.get("features", {})
    if model_key not in MAIN_MODELS:
        raise HTTPException(404, f"Unknown model_key '{model_key}'")

    model = MAIN_MODELS[model_key]
    meta = MAIN_CONFIG["models"][model_key]
    features = meta["features"]

    full_row = DF[ALL_COLS].median().copy()
    for k, v in overrides.items():
        if k in full_row.index:
            full_row[k] = float(v)

    X_scaled_full = MAIN_SCALER.transform(pd.DataFrame([full_row.values], columns=ALL_COLS))[0]
    X_scaled_selected = pd.DataFrame([X_scaled_full], columns=ALL_COLS)[features]

    pred = int(model.predict(X_scaled_selected)[0])
    proba = model.predict_proba(X_scaled_selected)[0] if hasattr(model, "predict_proba") else None
    bg = background_for(MAIN_SCALER, ALL_COLS, features)
    shap_contrib = explain_single(model, features, X_scaled_selected, bg)

    return {
        "prediction": "PD" if pred == 1 else "Healthy",
        "pd_probability": float(proba[1]) if proba is not None else None,
        "true_label": None,
        "shap": shap_contrib,
        "narrative": narrative_for(shap_contrib, full_row),
    }


@app.post("/api/predict/audio")
async def predict_audio(file: UploadFile = File(...), gender: int = Form(0)):
    if LIVE_MIC_MODEL is None:
        raise HTTPException(404, "No live-mic model found. Run `python -m src.train_live_mic_model` first.")

    audio_bytes = await file.read()
    try:
        try:
            # Plain containers (WAV/FLAC/OGG) — uploaded files are often these.
            y, sr = sf.read(io.BytesIO(audio_bytes), always_2d=False)
        except Exception:
            # Browser MediaRecorder output (WebM/Opus) — libsndfile can't
            # read this container at all, so decode it via PyAV instead.
            y, sr = decode_browser_audio(audio_bytes)
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = y.astype(np.float32)
        target_sr = 16000
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        duration = len(y) / sr
        if duration < 1.0:
            raise HTTPException(400, f"Recording is only {duration:.1f}s — please record at least 1-2 seconds.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not decode this audio file: {e}")

    from src.audio_features import extract_features

    try:
        feats = extract_features(y, sr, gender)
    except Exception as e:
        raise HTTPException(400, f"Feature extraction failed: {e}")

    live_all_cols = list(LIVE_MIC_SCALER.feature_names_in_)
    row = pd.Series(feats)[live_all_cols]

    nan_cols = [c for c in live_all_cols if pd.isna(row[c])]
    warning = None
    if nan_cols:
        if len(nan_cols) > len(live_all_cols) // 2:
            raise HTTPException(
                422,
                f"Could not reliably measure voice pulses in this recording ({len(nan_cols)} of "
                f"{len(live_all_cols)} features failed) — try a clearer, sustained \"aaaah\" recording."
            )
        warning = f"{len(nan_cols)} feature(s) could not be measured and were filled with dataset medians: {', '.join(nan_cols)}"
        medians = DF[live_all_cols].median()
        for c in nan_cols:
            row[c] = medians[c]

    X_scaled_full = LIVE_MIC_SCALER.transform(pd.DataFrame([row.values], columns=live_all_cols))[0]
    live_features = LIVE_MIC_CONFIG["features"]
    X_scaled_selected = pd.DataFrame([X_scaled_full], columns=live_all_cols)[live_features]
    X_scaled_selected_clipped = X_scaled_selected.clip(lower=-5, upper=5, axis=1)

    pred = int(LIVE_MIC_MODEL.predict(X_scaled_selected_clipped)[0])
    proba = LIVE_MIC_MODEL.predict_proba(X_scaled_selected_clipped)[0]
    bg = background_for(LIVE_MIC_SCALER, live_all_cols, live_features)
    shap_contrib = explain_single(LIVE_MIC_MODEL, live_features, X_scaled_selected_clipped, bg)
    narrative = narrative_for(shap_contrib, row)

    diagnostics = [
        {"feature": c, "raw_value": float(row[c]), "dataset_median": float(DF[c].median()) if c in DF.columns else None,
         "z_score": float(X_scaled_full[i])}
        for i, c in enumerate(live_all_cols)
    ]
    diagnostics.sort(key=lambda d: abs(d["z_score"]), reverse=True)

    return {
        "prediction": "PD" if pred == 1 else "Healthy",
        "pd_probability": float(proba[1]),
        "duration_seconds": float(duration),
        "sample_rate": int(sr),
        "warning": warning,
        "shap": shap_contrib,
        "narrative": narrative,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# Global explainability dashboard
# ---------------------------------------------------------------------------
@app.get("/api/explain/global")
def explain_global(model_key: str = "stacking", n_samples: int = 60):
    if model_key not in MAIN_MODELS:
        raise HTTPException(404, f"Unknown model_key '{model_key}'")

    cache_key = (model_key, n_samples)
    if cache_key in _shap_cache:
        shap_matrix, X_sample_selected, y_sample, features = _shap_cache[cache_key]
    else:
        model = MAIN_MODELS[model_key]
        features = MAIN_CONFIG["models"][model_key]["features"]

        sample_df = DF.sample(min(n_samples, len(DF)), random_state=42)
        X_scaled = pd.DataFrame(MAIN_SCALER.transform(sample_df[ALL_COLS]), columns=ALL_COLS, index=sample_df.index)
        X_sample_selected = X_scaled[features]

        bg = background_for(MAIN_SCALER, ALL_COLS, features, n=40)
        explainer = make_explainer(model, bg)
        shap_matrix = np.array(shap_values_for(explainer, X_sample_selected, nsamples=100))
        y_sample = sample_df[TARGET_COL].values
        _shap_cache[cache_key] = (shap_matrix, X_sample_selected, y_sample, features)

    importance = np.abs(shap_matrix).mean(axis=0)
    imp_df = pd.DataFrame({"feature": features, "mean_abs_shap": importance}) \
        .sort_values("mean_abs_shap", ascending=False).head(20)

    top_feat_idx = [features.index(f) for f in imp_df["feature"]]
    beeswarm = []
    for fi in top_feat_idx[:12]:
        feat_name = features[fi]
        for row_i in range(shap_matrix.shape[0]):
            beeswarm.append({
                "feature": feat_name,
                "shap_value": float(shap_matrix[row_i, fi]),
                "feature_value": float(X_sample_selected.iloc[row_i, fi]),
            })

    return {
        "n_pd": int((y_sample == 1).sum()),
        "n_healthy": int((y_sample == 0).sum()),
        "feature_importance": [{"feature": r.feature, "mean_abs_shap": float(r.mean_abs_shap)}
                                for r in imp_df.itertuples()],
        "beeswarm": beeswarm,
    }


# ---------------------------------------------------------------------------
# Serve frontend (static files)
# ---------------------------------------------------------------------------
@app.get("/")
def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")

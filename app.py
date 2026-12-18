"""NEUROVOICE Streamlit demo.

Three ways to provide a voice recording:
  1. Pick a real sample from the dataset (with a known ground-truth label).
  2. Enter feature values manually.
  3. Record/upload real audio — features are extracted live (src/audio_features.py)
     and run through a SEPARATE model trained only on the subset of features
     that can be honestly computed from raw audio (src/train_live_mic_model.py).

Modes 1 and 2 use the main research model (results/final_config.json, 150
features including wavelet-transform features taken directly from the
dataset). Mode 3 uses results/live_mic_config.json — a different, slightly
lower-ceiling model, because the wavelet features cannot be reliably
recomputed from a live recording (see src/audio_features.py for why).
"""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import streamlit as st
import matplotlib.pyplot as plt

from src.preprocessing import load_dataset, clean_dataset, TARGET_COL
from src.explain import make_explainer, shap_values_for

RESULTS_DIR = Path("results")

st.set_page_config(page_title="NEUROVOICE", page_icon="🧠", layout="wide")


def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }

    .block-container { padding-top: 1.5rem; max-width: 1200px; }

    .nv-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0d9488 100%);
        padding: 2.25rem 2.25rem;
        border-radius: 18px;
        color: white;
        display: flex;
        align-items: center;
        gap: 1.5rem;
        margin-bottom: 1.75rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.25);
    }
    .nv-hero-icon {
        font-size: 3rem;
        background: rgba(255,255,255,0.12);
        width: 4.5rem; height: 4.5rem;
        display: flex; align-items: center; justify-content: center;
        border-radius: 16px;
        flex-shrink: 0;
    }
    .nv-hero h1 { margin: 0; font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; }
    .nv-hero p { margin: 0.35rem 0 0.85rem 0; opacity: 0.92; font-size: 1rem; max-width: 640px; }
    .nv-badges { display: flex; gap: 0.5rem; flex-wrap: wrap; }
    .nv-badge {
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.28);
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.7rem 0.9rem 0.5rem 0.9rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    [data-testid="stMetricLabel"] { font-weight: 600; color: #475569; }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px !important;
        box-shadow: 0 2px 12px rgba(15, 23, 42, 0.05);
    }

    .stButton>button, .stDownloadButton>button {
        border-radius: 10px;
        font-weight: 600;
    }

    button[data-baseweb="tab"] {
        font-weight: 700;
        font-size: 0.95rem;
        padding-top: 0.5rem;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] h2 {
        color: #0d9488;
        font-weight: 800;
    }

    .nv-footer {
        margin-top: 2.5rem;
        padding: 1.25rem 1.5rem;
        border-top: 1px solid #e2e8f0;
        color: #64748b;
        font-size: 0.85rem;
        text-align: center;
        line-height: 1.6;
    }
    </style>
    """, unsafe_allow_html=True)


def render_hero():
    st.markdown("""
    <div class="nv-hero">
        <div class="nv-hero-icon">🧠</div>
        <div>
            <h1>NEUROVOICE</h1>
            <p>AI-Powered Intelligent Framework for Parkinson's Disease Detection Using Voice Signals —
            a non-invasive, explainable decision-support system built on real clinical voice data.</p>
            <div class="nv-badges">
                <span class="nv-badge">🔬 Explainable AI (SHAP)</span>
                <span class="nv-badge">🧬 Deep Learning + Stacking Ensemble</span>
                <span class="nv-badge">🎤 Real-Time Voice Analysis</span>
                <span class="nv-badge">✅ Nested Cross-Validation</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_footer():
    st.markdown("""
    <div class="nv-footer">
        NEUROVOICE — An AI-Powered Intelligent Framework for Parkinson's Disease Detection Using Voice Signals<br>
        SWE3004 · Software Design and Development Project · VIT · Under the Guidance of Dr. Uma K
    </div>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_main_artifacts():
    with open(RESULTS_DIR / "final_config.json") as f:
        config = json.load(f)
    scaler = joblib.load(RESULTS_DIR / "final_scaler.pkl")
    models = {key: joblib.load(RESULTS_DIR / meta["file"]) for key, meta in config["models"].items()}
    return models, scaler, config


@st.cache_resource
def load_live_mic_artifacts():
    path = RESULTS_DIR / "live_mic_config.json"
    if not path.exists():
        return None, None, None
    with open(path) as f:
        config = json.load(f)
    model = joblib.load(RESULTS_DIR / "live_mic_model.pkl")
    scaler = joblib.load(RESULTS_DIR / "live_mic_scaler.pkl")
    return model, scaler, config


@st.cache_data
def load_raw_data():
    return clean_dataset(load_dataset())


@st.cache_data(show_spinner="Computing global SHAP values across the sample (cached after first run)...")
def compute_global_shap(_models, model_key, _scaler, _config, _df, n_samples, random_state=42):
    """Batch SHAP computation for the dashboard. nsamples=100 (vs 'auto' used
    for single-prediction explanations) trades a little per-row approximation
    accuracy for ~30x speed, which is the right trade-off when aggregating
    over many rows rather than explaining one prediction precisely."""
    model = _models[model_key]
    features = _config["models"][model_key]["features"]
    all_cols = list(_scaler.feature_names_in_)

    sample_df = _df.sample(min(n_samples, len(_df)), random_state=random_state)
    X_scaled = pd.DataFrame(_scaler.transform(sample_df[all_cols]), columns=all_cols, index=sample_df.index)
    X_sel = X_scaled[features]

    bg_raw = _df[all_cols].sample(min(40, len(_df)), random_state=random_state)
    bg_scaled = pd.DataFrame(_scaler.transform(bg_raw), columns=all_cols)[features]

    explainer = make_explainer(model, bg_scaled)
    sv = shap_values_for(explainer, X_sel, nsamples=100)

    return np.array(sv), X_sel.reset_index(drop=True), sample_df[TARGET_COL].values


def explainability_dashboard(models, scaler, config, df):
    st.subheader("📊 Global Explainability Dashboard")
    st.caption(
        "The Prediction tab explains one recording at a time. This tab shows which acoustic "
        "features matter most **across many recordings** — the Global Feature Importance / "
        "Summary Plot / Beeswarm Plot parts of the XAI layer in the Review-1 system architecture "
        "(Fig 9.1), alongside the per-prediction Force Plot already on the Prediction tab."
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        model_key = st.radio("Model", list(config["models"].keys()),
                              format_func=lambda k: config["models"][k]["description"],
                              horizontal=True, key="dash_model")
    with col2:
        default_n = 60 if model_key == "stacking" else 100
        n_samples = st.slider("Sample size for analysis", 20, 150, default_n, step=10,
                               help="More samples = more representative plots, but slower "
                                    "(especially for the Stacking Ensemble).")

    features = config["models"][model_key]["features"]
    shap_matrix, X_sample_selected, y_sample = compute_global_shap(
        models, model_key, scaler, config, df, n_samples
    )

    n_pd = int((y_sample == 1).sum())
    n_healthy = int((y_sample == 0).sum())
    st.write(f"Computed SHAP values across **{len(X_sample_selected)} recordings** "
             f"({n_pd} PD / {n_healthy} Healthy).")

    st.subheader("Global Feature Importance")
    st.caption("Which features have the largest average influence on predictions, across all sampled recordings.")
    importance = np.abs(shap_matrix).mean(axis=0)
    imp_df = pd.DataFrame({"feature": features, "mean_abs_shap": importance}) \
        .sort_values("mean_abs_shap", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(imp_df["feature"][::-1], imp_df["mean_abs_shap"][::-1], color="#4c72b0")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top 20 most influential voice features")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Summary / Beeswarm Plot")
    st.caption(
        "Each dot is one recording. Its horizontal position shows how much that feature pushed "
        "the prediction toward PD (right) or Healthy (left); color shows whether the feature's "
        "own value was high (pink) or low (blue) for that recording."
    )
    import shap as shap_lib
    fig2 = plt.figure(figsize=(8, 8))
    shap_lib.summary_plot(shap_matrix, X_sample_selected, feature_names=features, show=False, max_display=20)
    st.pyplot(fig2)
    plt.close(fig2)


def render_prediction_and_shap(model, features, X_scaled_selected, true_label, background_df,
                                clip_outliers=False):
    """Shared rendering for prediction + SHAP, used by all three input modes.

    clip_outliers: for live-mic input, our feature extraction can't be
    verified against the original (proprietary, undocumented) extraction
    pipeline for every feature. A single badly-calibrated feature can produce
    an extreme z-score after scaling and single-handedly saturate a linear
    model's prediction. Clipping bounds any one feature's influence, and we
    surface how many features were extreme so the result is presented
    honestly rather than with false confidence.
    """
    if clip_outliers:
        X_scaled_selected = X_scaled_selected.clip(lower=-5, upper=5, axis=1)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Prediction")
        pred = model.predict(X_scaled_selected)[0]
        proba = model.predict_proba(X_scaled_selected)[0] if hasattr(model, "predict_proba") else None

        col1, col2 = st.columns(2)
        with col1:
            if pred == 1:
                st.error("**Prediction: Parkinson's Disease indicated**")
            else:
                st.success("**Prediction: Healthy / Non-Parkinson's**")
            if true_label is not None:
                true_str = "PD" if true_label == 1 else "Healthy"
                pred_str = "PD" if pred == 1 else "Healthy"
                if pred_str == true_str:
                    st.success(f"✅ Correct — ground truth for this sample is **{true_str}**")
                else:
                    st.warning(f"⚠️ Mismatch — ground truth for this sample is **{true_str}**, model said {pred_str}")
        with col2:
            if proba is not None:
                st.write("Prediction confidence:")
                st.progress(float(proba[1]), text=f"PD probability: {proba[1]:.1%}")

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Why did the model predict this? (SHAP)")
        with st.spinner("Computing SHAP explanation..."):
            explainer = make_explainer(model, background_df)
            sv = shap_values_for(explainer, X_scaled_selected)[0]

        shap_df = pd.DataFrame({
            "feature": features,
            "shap_value": np.array(sv).flatten(),
        }).sort_values("shap_value", key=abs, ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in shap_df["shap_value"]]
        ax.barh(shap_df["feature"][::-1], shap_df["shap_value"][::-1], color=colors[::-1])
        ax.set_xlabel("SHAP value (impact on PD prediction)")
        ax.set_title("Top contributing voice features for this prediction")
        st.pyplot(fig)
        st.caption("Red bars push the prediction toward Parkinson's; blue bars push toward Healthy.")


def dataset_and_manual_modes(mode, models, scaler, config, df):
    all_cols = list(scaler.feature_names_in_)

    with st.sidebar:
        st.header("Model")
        model_key = st.radio("Choose model", list(config["models"].keys()),
                              format_func=lambda k: config["models"][k]["description"])
        model = models[model_key]
        meta = config["models"][model_key]
        features = meta["features"]  # each model picked its own best feature count independently
        st.divider()
        st.write(f"**Feature selector:** {meta['selector'].upper()}")
        st.write(f"**Feature count (k):** {meta['k']}")
        st.divider()
        st.caption("Expected performance (5-fold subject-grouped nested CV):")
        for metric_name, p in meta["expected_performance_nested_cv"].items():
            st.metric(metric_name.capitalize(), f"{p['mean']:.1%}", delta=f"± {p['std']:.1%}", delta_color="off")

    if mode == "Pick a sample from the dataset":
        st.caption("The label shown is the real clinical diagnosis recorded in the dataset "
                   "(not something the model produced) — it's what the prediction below is checked against.")
        st.info(
            "⚠️ **The confidence shown below will look unrealistically high (often 99%+).** "
            "The deployed model is refit on 100% of the dataset for production use (standard "
            "practice), so every row here is one the model has already seen during training — "
            "this is closer to asking it to recall a memorized example than to predicting on new "
            "data. It is **not** a measure of real-world accuracy. The honest, trustworthy "
            "performance numbers are in the sidebar (expected accuracy/F1/etc. from 5-fold "
            "subject-grouped nested cross-validation on held-out subjects) — use those, not the "
            "confidence score on this screen, to judge the model."
        )
        label_filter = st.selectbox("Filter by true label", ["All", "PD only", "Healthy only"])
        if label_filter == "PD only":
            options = df.index[df[TARGET_COL] == 1]
        elif label_filter == "Healthy only":
            options = df.index[df[TARGET_COL] == 0]
        else:
            options = df.index
        idx = st.selectbox("Sample row", options,
                            format_func=lambda i: f"Row {i} (true label: {'PD' if df.loc[i, TARGET_COL]==1 else 'Healthy'})")
        full_row = df.loc[idx, all_cols].copy()
        true_label = df.loc[idx, TARGET_COL]
    else:
        st.write("Enter values for the top features used by the model (remaining features use dataset medians):")
        full_row = df[all_cols].median()
        cols = st.columns(3)
        for i, feat in enumerate(features[:15]):
            full_row[feat] = cols[i % 3].number_input(feat, value=float(full_row[feat]), format="%.4f")
        true_label = None

    X_scaled_full = scaler.transform(pd.DataFrame([full_row.values], columns=all_cols))[0]
    X_scaled_selected = pd.DataFrame([X_scaled_full], columns=all_cols)[features]

    bg_raw = df[all_cols].sample(min(80, len(df)), random_state=42)
    bg_scaled = pd.DataFrame(scaler.transform(bg_raw), columns=all_cols)[features]

    render_prediction_and_shap(model, features, X_scaled_selected, true_label, bg_scaled)


def live_microphone_mode(df):
    model, scaler, config = load_live_mic_artifacts()
    if model is None:
        st.error("No live-mic model found. Run `python -m src.train_live_mic_model` first.")
        return

    st.warning(
        "**Experimental mode.** This model uses only 32 classical Praat acoustic measures with "
        "unambiguous, standard formulas (jitter, shimmer, harmonicity, glottal pulses, intensity, "
        "formants, DFA, RPDE). MFCCs and wavelet-transform features used by the main research "
        "model (150 features selected from the dataset's 753) are deliberately excluded here: "
        "testing showed their exact scale depends "
        "on extraction parameters (frame rate, window settings) that can't be verified against the "
        "original dataset's undocumented software, and a mismatch there was previously causing "
        "every recording to be misclassified as PD regardless of content. Expected accuracy is "
        "correspondingly lower than the main model, and real-world microphone recordings typically "
        "score below curated lab datasets anyway (your own literature review notes this: Tougui et "
        "al. 2022 saw 65–75% accuracy on real smartphone recordings vs. 90%+ on curated data). "
        "Treat this as a mechanism demo, not a diagnosis."
    )

    with st.sidebar:
        st.header("Live-mic model")
        st.write(f"**Feature selector:** {config['selector'].upper()}")
        st.write(f"**Feature count (k):** {config['k']}")
        st.write(f"**Classifier:** {config['model_name']}")
        st.divider()
        st.caption("Expected performance (5-fold subject-grouped nested CV):")
        for metric_name, p in config["expected_performance_nested_cv"].items():
            st.metric(metric_name.capitalize(), f"{p['mean']:.1%}", delta=f"± {p['std']:.1%}", delta_color="off")

    gender_label = st.radio("Speaker gender (used for pitch range + a model feature)", ["Female", "Male"], horizontal=True)
    gender = 1 if gender_label == "Male" else 0

    st.write("Record a few seconds of a sustained vowel sound (e.g. \"aaaah\"), or upload a short .wav/.mp3 clip:")
    audio_value = st.audio_input("Record voice")
    uploaded_file = st.file_uploader("...or upload an audio file", type=["wav", "mp3", "ogg", "flac", "m4a"])
    audio_bytes = audio_value.read() if audio_value is not None else (uploaded_file.read() if uploaded_file else None)

    if audio_bytes is None:
        st.info("Waiting for a recording or uploaded file.")
        return

    try:
        y, sr = sf.read(io.BytesIO(audio_bytes), always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = y.astype(np.float32)
        target_sr = 16000
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
        duration = len(y) / sr
        if duration < 1.0:
            st.error(f"Recording is only {duration:.1f}s — please record at least 1-2 seconds of sustained voice.")
            return
    except Exception as e:
        st.error(f"Could not decode this audio file: {e}")
        return

    st.audio(audio_bytes)
    st.caption(f"Decoded {duration:.1f}s of audio at {sr} Hz.")

    from src.audio_features import extract_features, EXTRACTABLE_FEATURES

    with st.spinner("Extracting acoustic features..."):
        try:
            feats = extract_features(y, sr, gender)
        except Exception as e:
            st.error(f"Feature extraction failed on this recording (try a clearer, sustained-vowel "
                     f"recording with less background noise): {e}")
            return

    features = config["features"]
    all_cols = list(scaler.feature_names_in_)
    row = pd.Series(feats)[all_cols]

    # Jitter, shimmer, DFA and RPDE all depend on detecting enough voice
    # pulses (glottal periods). A short clip, background noise, or a
    # recording with no clear sustained voicing can leave Praat unable to
    # measure them, which comes back as NaN and would otherwise crash the
    # model (it requires finite input). Impute with the dataset's median for
    # that feature and tell the user plainly which measurements failed,
    # rather than silently presenting a prediction built on guessed values.
    nan_cols = [c for c in all_cols if pd.isna(row[c])]
    if nan_cols:
        if len(nan_cols) > len(all_cols) // 2:
            st.error(
                f"Could not reliably measure voice pulses in this recording ({len(nan_cols)} of "
                f"{len(all_cols)} features failed) — this usually means the clip is too short, too "
                f"quiet, too noisy, or doesn't contain clear sustained voicing (e.g. background "
                f"noise or silence). Please record 2-3 seconds of a clear, sustained \"aaaah\" and "
                f"try again."
            )
            return
        st.warning(
            f"⚠️ {len(nan_cols)} feature(s) could not be measured from this recording "
            f"(voice pulses were too unclear) and were filled in with the dataset's typical value "
            f"instead: {', '.join(nan_cols)}. For a more reliable result, try a clearer, sustained "
            f"vowel recording."
        )
        medians = df[all_cols].median()
        for c in nan_cols:
            row[c] = medians[c]

    X_scaled_full = scaler.transform(pd.DataFrame([row.values], columns=all_cols))[0]
    X_scaled_selected = pd.DataFrame([X_scaled_full], columns=all_cols)[features]

    with st.expander("🔍 Show extracted feature values (for diagnosing mic vs. upload differences)"):
        st.caption(
            "Mic and upload go through identical code — if the two give different predictions for "
            "the same utterance, it's because the actual measured values differ, most often because "
            "the browser's mic capture applies noise suppression / echo cancellation / auto gain "
            "control that smooths out jitter and shimmer, making live recordings look artificially "
            "cleaner than an uploaded file of the same voice. Compare the z-score column between a "
            "mic take and an upload of the same utterance to check."
        )
        diag = pd.DataFrame({
            "feature": all_cols,
            "raw_value": row[all_cols].values,
            "dataset_median": df[all_cols].median().values,
            "z_score": X_scaled_full,
        }).sort_values("z_score", key=abs, ascending=False)
        st.dataframe(diag, use_container_width=True, hide_index=True)

    bg_raw = df[all_cols].sample(min(80, len(df)), random_state=42)
    bg_scaled = pd.DataFrame(scaler.transform(bg_raw), columns=all_cols)[features]

    render_prediction_and_shap(model, features, X_scaled_selected, None, bg_scaled, clip_outliers=True)


def main():
    inject_custom_css()
    render_hero()

    if not (RESULTS_DIR / "final_config.json").exists():
        st.error("No trained model found yet. Run `python -m src.nested_cv` then "
                  "`python -m src.train_final_model` first.")
        st.stop()

    models, scaler, config = load_main_artifacts()
    df = load_raw_data()

    tab_predict, tab_dashboard = st.tabs(["🔮 Prediction", "📊 Explainability Dashboard"])

    with tab_predict:
        with st.container(border=True):
            st.subheader("1. Choose a voice recording")
            mode = st.radio(
                "Input source",
                ["Pick a sample from the dataset", "Enter feature values manually", "🎤 Live microphone / upload audio"],
                horizontal=True,
            )

            if mode == "🎤 Live microphone / upload audio":
                live_microphone_mode(df)
            else:
                dataset_and_manual_modes(mode, models, scaler, config, df)

    with tab_dashboard:
        with st.container(border=True):
            explainability_dashboard(models, scaler, config, df)

    render_footer()


if __name__ == "__main__":
    main()

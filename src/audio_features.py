"""Extract a HONEST subset of the Sakar et al. (2018) feature set directly
from a raw voice recording.

Scope and limitations (read before trusting this on real predictions):
  - Of the 753 original features, only 114 are computed here: jitter,
    shimmer, harmonicity, glottal pulses, intensity, formants, MFCCs and
    their deltas (see src/extractable_features.json for the exact list).
  - The remaining 639 features are built from a Tunable-Q Wavelet Transform
    (TQWT) and a 10-level wavelet-packet decomposition (Ea/Ed/det_*/app_*
    columns) using the original authors' own extraction software. There is
    no verified, freely available Python implementation of TQWT, and this
    project has no access to the original raw audio to validate a
    reimplementation against. Rather than silently fabricate those 639
    columns with unverified code, they are excluded outright and the model
    used for live-microphone predictions (results/live_mic_model_*.pkl) was
    retrained on only the 114-feature subset — so the model and the
    extraction code are at least internally consistent, even though this
    means lower accuracy than the full-feature research model.
  - Even within the 114 computed features, exact numerical agreement with
    the original paper's Praat/MFCC parameterization cannot be verified
    (same caveat: no paired raw audio + ground-truth feature values to
    check against). Treat live-microphone predictions as a demonstration
    of the mechanism, not a clinically validated measurement.
"""
import json
from pathlib import Path

import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call

WHITELIST_PATH = Path(__file__).parent / "extractable_features.json"
with open(WHITELIST_PATH) as f:
    EXTRACTABLE_FEATURES = json.load(f)

MFCC_ORDINALS = ["0th", "1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th",
                  "10th", "11th", "12th"]


def _recurrence_period_density_entropy(period_seq: np.ndarray, m: int = 3, tau: int = 1,
                                        n_bins: int = 50) -> float:
    """Best-effort RPDE: phase-space embedding of the pulse-period sequence,
    recurrence-time histogram, normalized Shannon entropy. See module
    docstring for the accuracy caveat."""
    n = len(period_seq)
    if n < (m - 1) * tau + 10:
        return float("nan")
    N = n - (m - 1) * tau
    X = np.array([period_seq[i:i + (m - 1) * tau + 1:tau] for i in range(N)])
    std = period_seq.std()
    if std == 0 or np.isnan(std):
        return float("nan")
    threshold = 0.2 * std
    recurrence_times = []
    for i in range(N):
        dists = np.max(np.abs(X - X[i]), axis=1)
        close = np.where(dists < threshold)[0]
        close = close[close > i]
        if len(close) > 0:
            recurrence_times.append(close[0] - i)
    if not recurrence_times:
        return float("nan")
    hist, _ = np.histogram(recurrence_times, bins=n_bins, density=False)
    probs = hist[hist > 0] / len(recurrence_times)
    entropy = -np.sum(probs * np.log(probs))
    return float(entropy / np.log(n_bins))


def extract_features(y: np.ndarray, sr: int, gender: int) -> dict:
    """y: mono float32 audio in [-1, 1]. gender: 0=Female, 1=Male (matches
    the dataset's own convention, inferred from formant statistics).
    Returns a dict covering every name in EXTRACTABLE_FEATURES."""
    feats = {"gender": gender}

    # Recording gain (mic distance, input volume, device) varies uncontrollably
    # between users and has nothing to do with vocal pathology, but heavily
    # affects amplitude-sensitive features (intensity, MFCC energy terms). The
    # dataset's original recordings were presumably captured under fixed,
    # calibrated studio conditions we can't replicate — RMS-normalizing to a
    # fixed level at least removes gain as a source of spurious variance
    # between different live recordings of the same voice.
    rms = np.sqrt(np.mean(y.astype(np.float64) ** 2))
    if rms > 1e-8:
        y = (y.astype(np.float64) * (0.1 / rms)).astype(np.float32)

    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)

    # --- Pitch / glottal pulses ---------------------------------------
    f0_floor = 75 if gender == 1 else 100
    f0_ceiling = 300 if gender == 1 else 500
    point_process = call(snd, "To PointProcess (periodic, cc)", f0_floor, f0_ceiling)
    n_pulses = call(point_process, "Get number of points")
    times = np.array([call(point_process, "Get time from index", i) for i in range(1, int(n_pulses) + 1)])
    periods = np.diff(times) if len(times) > 1 else np.array([])

    feats["numPulses"] = float(n_pulses)
    feats["numPeriodsPulses"] = float(len(periods))
    feats["meanPeriodPulses"] = float(np.mean(periods)) if len(periods) else 0.0
    feats["stdDevPeriodPulses"] = float(np.std(periods)) if len(periods) else 0.0

    # --- Jitter ----------------------------------------------------------
    jitter_args = (0, 0, 0.0001, 0.02, 1.3)
    feats["locPctJitter"] = call(point_process, "Get jitter (local)", *jitter_args) * 100
    feats["locAbsJitter"] = call(point_process, "Get jitter (local, absolute)", *jitter_args)
    feats["rapJitter"] = call(point_process, "Get jitter (rap)", *jitter_args)
    feats["ppq5Jitter"] = call(point_process, "Get jitter (ppq5)", *jitter_args)
    feats["ddpJitter"] = call(point_process, "Get jitter (ddp)", *jitter_args)

    # --- Shimmer -----------------------------------------------------------
    shimmer_args = (0, 0, 0.0001, 0.02, 1.3, 1.6)
    feats["locShimmer"] = call([snd, point_process], "Get shimmer (local)", *shimmer_args)
    feats["locDbShimmer"] = call([snd, point_process], "Get shimmer (local_dB)", *shimmer_args)
    feats["apq3Shimmer"] = call([snd, point_process], "Get shimmer (apq3)", *shimmer_args)
    feats["apq5Shimmer"] = call([snd, point_process], "Get shimmer (apq5)", *shimmer_args)
    feats["apq11Shimmer"] = call([snd, point_process], "Get shimmer (apq11)", *shimmer_args)
    feats["ddaShimmer"] = call([snd, point_process], "Get shimmer (dda)", *shimmer_args)

    # --- Harmonicity ---------------------------------------------------
    # The dataset's own value ranges reveal the convention (verified against
    # data/pd_speech_features.csv): meanHarmToNoiseHarmonicity is classic
    # dB-scale HNR (range ~1.7-33), while meanAutoCorrHarmonicity and
    # meanNoiseToHarmHarmonicity are normalized [0,1] harmonic/noise energy
    # ratios derived from it — NOT the raw linear HNR ratio (which would be
    # in the hundreds/thousands and completely dominate a standardized
    # feature vector as a spurious outlier).
    harmonicity = call(snd, "To Harmonicity (cc)", 0.01, f0_floor, 0.1, 1.0)
    hnr_db = call(harmonicity, "Get mean", 0, 0)
    if np.isnan(hnr_db):
        hnr_db = 0.0
    hnr_linear = 10 ** (hnr_db / 10)
    feats["meanHarmToNoiseHarmonicity"] = float(hnr_db)
    feats["meanAutoCorrHarmonicity"] = float(hnr_linear / (1 + hnr_linear))
    feats["meanNoiseToHarmHarmonicity"] = float(1 / (1 + hnr_linear))

    # --- Intensity ----------------------------------------------------
    intensity = call(snd, "To Intensity", 100, 0, "yes")
    feats["minIntensity"] = call(intensity, "Get minimum", 0, 0, "Parabolic")
    feats["maxIntensity"] = call(intensity, "Get maximum", 0, 0, "Parabolic")
    feats["meanIntensity"] = call(intensity, "Get mean", 0, 0, "energy")

    # --- Formants -------------------------------------------------------
    ceiling = 5000 if gender == 0 else 5000
    formant = call(snd, "To Formant (burg)", 0.0025, 5, ceiling, 0.025, 50)
    duration = snd.get_total_duration()
    sample_times = np.arange(0.02, duration - 0.02, 0.01)
    for fn in [1, 2, 3, 4]:
        vals, bws = [], []
        for t in sample_times:
            v = call(formant, "Get value at time", fn, t, "Hertz", "Linear")
            b = call(formant, "Get bandwidth at time", fn, t, "Hertz", "Linear")
            if not np.isnan(v):
                vals.append(v)
            if not np.isnan(b):
                bws.append(b)
        feats[f"f{fn}"] = float(np.mean(vals)) if vals else 0.0
        feats[f"b{fn}"] = float(np.mean(bws)) if bws else 0.0

    # --- Nonlinear dynamics (DFA, RPDE) on the pulse-period sequence ------
    if len(periods) >= 20:
        try:
            import nolds
            feats["DFA"] = float(nolds.dfa(periods))
        except Exception:
            feats["DFA"] = float("nan")
        feats["RPDE"] = _recurrence_period_density_entropy(periods)
    else:
        feats["DFA"] = float("nan")
        feats["RPDE"] = float("nan")

    # --- MFCCs + deltas ------------------------------------------------
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    delta1 = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)

    for i, ordinal in enumerate(MFCC_ORDINALS):
        feats[f"mean_MFCC_{ordinal}_coef"] = float(np.mean(mfcc[i]))
        feats[f"std_MFCC_{ordinal}_coef"] = float(np.std(mfcc[i]))
        key_suffix = "0th_delta" if i == 0 else f"{ordinal}_delta"
        feats[f"mean_{key_suffix}"] = float(np.mean(delta1[i]))
        feats[f"std_{key_suffix}"] = float(np.std(delta1[i]))
        key_suffix2 = "delta_delta_0th" if i == 0 else f"{ordinal}_delta_delta"
        feats[f"mean_{key_suffix2}"] = float(np.mean(delta2[i]))
        feats[f"std_{key_suffix2}"] = float(np.std(delta2[i]))

    # log-energy deltas (0th MFCC coefficient is the closest available proxy
    # for log frame energy in this feature set)
    feats["mean_delta_log_energy"] = feats["mean_0th_delta"]
    feats["std_delta_log_energy"] = feats["std_0th_delta"]
    feats["mean_delta_delta_log_energy"] = feats["mean_delta_delta_0th"]
    feats["std_delta_delta_log_energy"] = feats["std_delta_delta_0th"]

    missing = [c for c in EXTRACTABLE_FEATURES if c not in feats]
    if missing:
        raise RuntimeError(f"audio_features.extract_features did not produce: {missing}")

    return {k: feats[k] for k in EXTRACTABLE_FEATURES}

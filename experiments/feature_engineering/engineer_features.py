# -*- coding: utf-8 -*-
"""Candidate engineered features for the NEUROVOICE Sakar dataset.

Every feature below is a DETERMINISTIC, ROW-WISE function of that
recording's own existing raw columns (a ratio, product, difference, or
sum of columns already in the dataset). None of them use any population
statistic (no mean/std fit across rows), so computing them is leakage-free
by construction and can safely happen before the train/test split -- the
same way the original 753 columns are themselves pre-computed per
recording. Fold-sensitive steps (StandardScaler, mRMR feature selection)
still run inside each fold only, exactly as in the rest of this project.

Each feature has a one-line scientific rationale, grounded in established
voice-pathology / PD-speech literature, not invented ad hoc:
"""
import numpy as np
import pandas as pd

EPS = 1e-8

FEATURE_RATIONALE = {}


def _reg(name, rationale):
    FEATURE_RATIONALE[name] = rationale


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a COPY of df with engineered columns appended. Does not
    modify df in place."""
    out = df.copy()

    # --- 1. Jitter/Shimmer perturbation ratios (comparable-scale measures) ---
    # Rationale: PD dysarthria involves both pitch-period (jitter) and
    # amplitude (shimmer) instability; their relative balance, not just
    # absolute magnitude, is a recognized dysphonia descriptor
    # (Tsanas et al. 2012 use exactly this kind of composite ratio).
    out["eng_jitter_shimmer_ratio"] = out["locPctJitter"] / (out["locShimmer"] + EPS)
    _reg("eng_jitter_shimmer_ratio", "locPctJitter / locShimmer -- joint pitch/amplitude instability balance")

    out["eng_jitter_rap_ppq5_ratio"] = out["rapJitter"] / (out["ppq5Jitter"] + EPS)
    _reg("eng_jitter_rap_ppq5_ratio", "rapJitter / ppq5Jitter -- short- vs. medium-window jitter consistency")

    out["eng_shimmer_apq3_apq5_ratio"] = out["apq3Shimmer"] / (out["apq5Shimmer"] + EPS)
    _reg("eng_shimmer_apq3_apq5_ratio", "apq3Shimmer / apq5Shimmer -- short- vs. medium-window shimmer consistency")

    out["eng_shimmer_apq5_apq11_ratio"] = out["apq5Shimmer"] / (out["apq11Shimmer"] + EPS)
    _reg("eng_shimmer_apq5_apq11_ratio", "apq5Shimmer / apq11Shimmer -- medium- vs. long-window shimmer consistency")

    # --- 2. Nonlinear dynamics composites (DFA, RPDE, PPE) ------------------
    # Rationale: all three are independently elevated in PD voices (confirmed
    # directly in this project's own PD-vs-Healthy comparison). Their
    # interaction may capture joint vocal-fold irregularity beyond any one
    # measure alone -- a composite "nonlinear instability index" is used in
    # Little et al.'s own PD-voice work.
    out["eng_dfa_rpde_product"] = out["DFA"] * out["RPDE"]
    _reg("eng_dfa_rpde_product", "DFA * RPDE -- joint nonlinear irregularity")

    out["eng_dfa_rpde_ratio"] = out["DFA"] / (out["RPDE"] + EPS)
    _reg("eng_dfa_rpde_ratio", "DFA / RPDE -- relative dominance of fractal scaling vs. recurrence irregularity")

    out["eng_nonlinear_composite"] = out["DFA"] + out["RPDE"] + out["PPE"]
    _reg("eng_nonlinear_composite", "DFA + RPDE + PPE -- additive nonlinear instability index")

    # --- 3. MFCC coefficient of variation (13 features) ---------------------
    # Rationale: normalizing each MFCC coefficient's variability by its own
    # mean level (coefficient of variation) separates RELATIVE instability
    # from absolute spectral level -- standard signal-processing technique,
    # not previously computed among the original 753 columns.
    for n, ordinal in enumerate(["0th", "1st", "2nd", "3rd", "4th", "5th", "6th", "7th",
                                  "8th", "9th", "10th", "11th", "12th"]):
        mean_col = f"mean_MFCC_{ordinal}_coef"
        std_col = f"std_MFCC_{ordinal}_coef"
        name = f"eng_mfcc_cov_{ordinal}"
        out[name] = out[std_col] / (out[mean_col].abs() + EPS)
        _reg(name, f"{std_col} / |{mean_col}| -- normalized relative variability of MFCC coefficient {ordinal}")

    # --- 4. MFCC delta-to-level ratios (articulatory rate, 5 features) ------
    # Rationale: PD hypokinetic dysarthria is characterized by REDUCED and
    # SLOWED articulatory movement. The delta (frame-to-frame change)
    # relative to the coefficient's own level approximates a normalized rate
    # of articulatory change -- directly motivated by the known PD symptom,
    # not just "more features for the sake of it".
    for ordinal in ["1st", "2nd", "3rd", "4th", "5th"]:
        mean_col = f"mean_MFCC_{ordinal}_coef"
        delta_col = f"mean_{ordinal}_delta"
        name = f"eng_mfcc_delta_rate_{ordinal}"
        out[name] = out[delta_col] / (out[mean_col].abs() + EPS)
        _reg(name, f"{delta_col} / |{mean_col}| -- relative articulatory change rate for MFCC {ordinal}")

    # --- 5. TQWT adjacent-decomposition-level energy ratios (9 features) ---
    # Rationale: ratios between ADJACENT wavelet sub-band energies describe
    # spectral slope/tilt across frequency bands -- a recognized spectral-
    # shape descriptor -- rather than any single band's absolute energy.
    # Levels chosen are ones already confirmed relevant by this project's own
    # mRMR@150 selection (6, 11-15, 25-27, 33-35), so this is grounded in
    # already-observed signal, not an arbitrary level choice.
    adjacent_pairs = [(6, 7), (11, 12), (12, 13), (13, 14), (14, 15),
                       (25, 26), (26, 27), (33, 34), (34, 35)]
    for a, b in adjacent_pairs:
        col_a, col_b = f"tqwt_energy_dec_{a}", f"tqwt_energy_dec_{b}"
        name = f"eng_tqwt_energy_ratio_{a}_{b}"
        out[name] = out[col_a] / (out[col_b].abs() + EPS)
        _reg(name, f"{col_a} / {col_b} -- spectral energy slope between adjacent wavelet sub-bands {a}/{b}")

    # --- 6. TQWT adjacent-decomposition-level kurtosis differences (4) -----
    # Rationale: change in peakedness/impulsiveness across adjacent sub-bands
    # relates to breathiness/noise-burst characteristics of the signal.
    kurt_pairs = [(26, 27), (27, 28), (34, 35), (35, 36)]
    for a, b in kurt_pairs:
        col_a, col_b = f"tqwt_kurtosisValue_dec_{a}", f"tqwt_kurtosisValue_dec_{b}"
        name = f"eng_tqwt_kurtosis_diff_{a}_{b}"
        out[name] = out[col_a] - out[col_b]
        _reg(name, f"{col_a} - {col_b} -- change in spectral peakedness across adjacent sub-bands {a}/{b}")

    # --- 7. Intensity dynamics (2 features) ---------------------------------
    # Rationale: reduced loudness variability (hypophonia, monotone speech)
    # is a well-established clinical marker of PD speech.
    out["eng_intensity_range"] = out["maxIntensity"] - out["minIntensity"]
    _reg("eng_intensity_range", "maxIntensity - minIntensity -- loudness dynamic range (reduced in PD hypophonia)")

    out["eng_intensity_cov"] = (out["maxIntensity"] - out["minIntensity"]) / (out["meanIntensity"].abs() + EPS)
    _reg("eng_intensity_cov", "(maxIntensity - minIntensity) / meanIntensity -- normalized loudness variability")

    # --- 8. Formant dispersion (1 feature) ----------------------------------
    # Rationale: reduced vowel space (F2-F1 distance) is an established PD
    # marker of imprecise articulation.
    out["eng_formant_dispersion"] = out["f2"] - out["f1"]
    _reg("eng_formant_dispersion", "f2 - f1 -- formant dispersion / vowel-space proxy (reduced in PD)")

    return out


def engineered_column_names():
    return list(FEATURE_RATIONALE.keys())


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.preprocessing import load_dataset, clean_dataset

    df = clean_dataset(load_dataset())
    out = add_engineered_features(df)
    new_cols = engineered_column_names()
    print(f"Base columns: {df.shape[1]}, after engineering: {out.shape[1]} "
          f"(+{len(new_cols)} engineered features)")
    print(f"\nAny NaN/inf introduced? "
          f"{out[new_cols].isna().sum().sum()} NaN, "
          f"{np.isinf(out[new_cols].values).sum()} inf")
    print("\nEngineered features and rationale:")
    for name, rationale in FEATURE_RATIONALE.items():
        print(f"  {name}: {rationale}")

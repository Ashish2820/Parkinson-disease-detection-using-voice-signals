"""Build a combined Sakar+Oxford dataset on their common, mappable features,
to test whether more subjects (284 vs 252) at the cost of fewer features (16
vs 150+) genuinely helps accuracy.

Real risk this script exists specifically to avoid: several of the 16
conceptually-matched features (jitter, shimmer, PPE) differ by 2-4x in mean
value between the two datasets (see conversation) — almost certainly
different extraction software/pipeline conventions between the two research
groups, not a real difference in vocal pathology. Naively combining raw
values would let a model learn "which dataset is this recording from" as a
shortcut correlated with, but not equal to, genuine PD signal. RPDE, DFA,
and HNR are excellently matched (near-identical scale) and don't need this;
the rest get per-source z-scoring (standardize each dataset's own values
using its own mean/std) BEFORE combining, so what the combined model sees is
each subject's value relative to their own study's population, not the raw
scale that leaks source identity.
"""
import pandas as pd
import numpy as np

from src.preprocessing import load_dataset, clean_dataset

# sakar_column -> oxford_column
FEATURE_MAP = {
    "locPctJitter": "MDVP:Jitter(%)",
    "locAbsJitter": "MDVP:Jitter(Abs)",
    "rapJitter": "MDVP:RAP",
    "ppq5Jitter": "MDVP:PPQ",
    "ddpJitter": "Jitter:DDP",
    "locShimmer": "MDVP:Shimmer",
    "locDbShimmer": "MDVP:Shimmer(dB)",
    "apq3Shimmer": "Shimmer:APQ3",
    "apq5Shimmer": "Shimmer:APQ5",
    "apq11Shimmer": "MDVP:APQ",
    "ddaShimmer": "Shimmer:DDA",
    "meanNoiseToHarmHarmonicity": "NHR",
    "meanHarmToNoiseHarmonicity": "HNR",
    "RPDE": "RPDE",
    "DFA": "DFA",
    "PPE": "PPE",
}
# These matched near-perfectly in scale/range -- no harmonization needed.
WELL_MATCHED = {"RPDE", "DFA", "meanHarmToNoiseHarmonicity"}
COMBINED_PATH = "data/combined_sakar_oxford.csv"


def build():
    sakar = clean_dataset(load_dataset("data/pd_speech_features.csv"))
    oxford = clean_dataset(load_dataset("data/parkinsons_oxford.data"))

    sakar_feats = sakar[list(FEATURE_MAP.keys())].copy()
    sakar_feats.columns = list(FEATURE_MAP.keys())  # already sakar names
    sakar_feats["target"] = sakar["class"].astype(int)
    sakar_feats["group"] = "sakar_" + sakar["id"].astype(str)
    sakar_feats["source"] = "sakar"

    oxford_feats = oxford[list(FEATURE_MAP.values())].copy()
    oxford_feats.columns = list(FEATURE_MAP.keys())  # rename to sakar-style names
    oxford_feats["target"] = oxford["status"].astype(int)
    oxford_feats["group"] = "oxford_" + oxford["name"].str.extract(r"phon_R\d+_(S\d+)")[0]
    oxford_feats["source"] = "oxford"

    combined = pd.concat([sakar_feats, oxford_feats], ignore_index=True)

    # Per-source harmonization for everything except the well-matched trio.
    feature_cols = list(FEATURE_MAP.keys())
    to_harmonize = [c for c in feature_cols if c not in WELL_MATCHED]
    for source in ["sakar", "oxford"]:
        mask = combined["source"] == source
        for col in to_harmonize:
            vals = combined.loc[mask, col]
            combined.loc[mask, col] = (vals - vals.mean()) / (vals.std() + 1e-9)

    combined.to_csv(COMBINED_PATH, index=False)
    print(f"Saved {COMBINED_PATH}: {combined.shape[0]} rows "
          f"({(combined.source=='sakar').sum()} Sakar + {(combined.source=='oxford').sum()} Oxford), "
          f"{combined['group'].nunique()} unique subjects, {len(feature_cols)} features")
    print(f"Harmonized (per-source z-scored): {to_harmonize}")
    print(f"Not harmonized (already well-matched): {sorted(WELL_MATCHED)}")
    print(f"Class balance:\n{combined['target'].value_counts(normalize=True)}")
    return combined


if __name__ == "__main__":
    build()

# -*- coding: utf-8 -*-
"""Phase 1 & 2: Independent inspection of the UCI Parkinson Speech Dataset
with Multiple Types of Sound Recordings (Sakar et al., 2013), UCI ID 301.

READ-ONLY with respect to the existing NEUROVOICE project: this script only
reads files under data/sakar2013/ (the raw download) and writes its own
outputs under experiments/dataset_investigation/. It does not import from,
call, or modify anything in src/, webapp/, or results/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW_DIR = Path("data/sakar2013")
OUT_DIR = Path("experiments/dataset_investigation")
PROFILE_DIR = OUT_DIR / "profile"
FIG_DIR = OUT_DIR / "figures"

# Column order per Sakar et al. (2013), Table 1 -- this is the documented,
# standard column layout for this exact UCI dataset (no separate .names/
# readme file ships in the UCI download; the archive contains only
# train_data.txt and test_data.txt).
FEATURE_COLS = [
    "jitter_local", "jitter_local_abs", "jitter_rap", "jitter_ppq5", "jitter_ddp",
    "shimmer_local", "shimmer_local_dB", "shimmer_apq3", "shimmer_apq5", "shimmer_apq11", "shimmer_dda",
    "AC_autocorrelation", "NTH_noise_to_harmonics", "HTN_harmonics_to_noise",
    "median_pitch", "mean_pitch", "std_pitch", "min_pitch", "max_pitch",
    "num_pulses", "num_periods", "mean_period", "std_period",
    "frac_unvoiced_frames", "num_voice_breaks", "degree_voice_breaks",
]
assert len(FEATURE_COLS) == 26

TRAIN_COLS = ["subject_id"] + FEATURE_COLS + ["UPDRS", "class"]
TEST_COLS = ["subject_id"] + FEATURE_COLS + ["class"]


def load():
    train = pd.read_csv(RAW_DIR / "train_data.txt", header=None, names=TRAIN_COLS)
    test = pd.read_csv(RAW_DIR / "test_data.txt", header=None, names=TEST_COLS)
    return train, test


def profile_dataset(train, test):
    report = {}

    # --- 1-2: name/source -------------------------------------------------
    report["dataset_name"] = "Parkinson Speech Dataset with Multiple Types of Sound Recordings"
    report["source"] = ("Sakar, B.E., Isenkul, M.E., Sakar, C.O., Sertbas, A., Gurgen, F., Delil, S., "
                         "Apaydin, H., Kursun, O. (2013). UCI Machine Learning Repository, dataset ID 301. "
                         "https://archive.ics.uci.edu/dataset/301")
    report["already_cited_in_project"] = ("Yes -- Reference #9 in the existing NEUROVOICE Review-2 document "
                                           "(same first author, 2013 paper, earlier/smaller companion dataset "
                                           "to the main 756-recording Sakar dataset already in use).")

    # --- 3: files/format ----------------------------------------------------
    report["files"] = {
        "train_data.txt": {"rows": int(train.shape[0]), "cols": int(train.shape[1])},
        "test_data.txt": {"rows": int(test.shape[0]), "cols": int(test.shape[1])},
    }
    report["format"] = "Plain-text CSV, no header row, no raw audio -- pre-extracted numerical features only."
    report["contains_raw_audio"] = False

    # --- 4-6: participants, counts, labels ----------------------------------
    train_subjects = train["subject_id"].unique()
    test_subjects = test["subject_id"].unique()
    report["train"] = {
        "n_recordings": int(len(train)),
        "n_subjects": int(len(train_subjects)),
        "recordings_per_subject": train.groupby("subject_id").size().to_dict(),
        "class_counts_recordings": train["class"].value_counts().to_dict(),
    }
    # subject-level class: does every recording for a subject share one label?
    subj_class_nunique = train.groupby("subject_id")["class"].nunique()
    report["train"]["label_consistent_within_subject"] = bool((subj_class_nunique == 1).all())
    subj_class = train.groupby("subject_id")["class"].first()
    report["train"]["class_counts_subjects"] = subj_class.value_counts().to_dict()

    report["test"] = {
        "n_recordings": int(len(test)),
        "n_subjects": int(len(test_subjects)),
        "recordings_per_subject": test.groupby("subject_id").size().to_dict(),
        "class_counts_recordings": test["class"].value_counts().to_dict(),
        "note": "All test subjects are class=1 (PD). No Healthy controls in this file -- it is NOT a "
                "healthy-vs-PD evaluation split; the original paper used it for a separate sound-type "
                "consistency analysis.",
    }

    # Are train and test subject ID pools disjoint or overlapping?
    overlap = set(train_subjects) & set(test_subjects)
    report["train_test_subject_id_overlap"] = {
        "overlapping_ids": sorted(int(x) for x in overlap),
        "note": ("Subject IDs 1..40 (train) and 1..28 (test) are each a SEPARATE local numbering scheme "
                 "for two different cohorts per the original paper (train: 20 PD+20 Healthy from one group; "
                 "test: 28 additional PD patients from Istanbul). Numeric overlap in the ID column does NOT "
                 "imply the same physical person -- there is no reliable way to recover a global participant "
                 "identity linking train and test from this file alone."),
    }

    # --- 7-8: columns and roles ----------------------------------------------
    report["columns"] = {
        "subject_id": "Participant identifier (local to each file; not a global ID across train/test)",
        "feature_columns (26)": FEATURE_COLS,
        "UPDRS": "Unified Parkinson's Disease Rating Scale motor score (train only; metadata/severity, not used as a classification target here)",
        "class": "Target label: 0 = Healthy control, 1 = Parkinson's Disease",
    }

    # --- 9: data quality -----------------------------------------------------
    for name, df in [("train", train), ("test", test)]:
        dq = {
            "missing_values_total": int(df.isna().sum().sum()),
            "missing_values_by_column": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
            "duplicate_rows": int(df.duplicated().sum()),
            "n_negative_values_in_feature_cols": int((df[FEATURE_COLS] < 0).sum().sum()),
            "n_zero_variance_feature_cols": int((df[FEATURE_COLS].std() == 0).sum()),
            "infinite_values": int(np.isinf(df[FEATURE_COLS].values).sum()),
        }
        report[f"{name}_data_quality"] = dq

    return report, subj_class, train_subjects, test_subjects


def make_figures(train, test, subj_class):
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Class distribution (recordings) -- train
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    train["class"].map({0: "Healthy", 1: "PD"}).value_counts().plot(
        kind="bar", ax=axes[0], color=["#4D8DFF", "#EF5A6F"])
    axes[0].set_title("Train: recordings per class")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("count")

    subj_class.map({0: "Healthy", 1: "PD"}).value_counts().plot(
        kind="bar", ax=axes[1], color=["#4D8DFF", "#EF5A6F"])
    axes[1].set_title("Train: subjects per class")
    axes[1].set_xlabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # Recordings-per-subject distribution
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    train.groupby("subject_id").size().plot(kind="bar", ax=axes[0], color="#19B89A")
    axes[0].set_title("Train: recordings per subject (id 1-40)")
    axes[0].set_xlabel("subject_id")
    axes[0].set_ylabel("n recordings")
    axes[0].tick_params(axis="x", labelsize=6)

    test.groupby("subject_id").size().plot(kind="bar", ax=axes[1], color="#E8A33D")
    axes[1].set_title("Test: recordings per subject (id 1-28, all PD)")
    axes[1].set_xlabel("subject_id")
    axes[1].tick_params(axis="x", labelsize=6)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "recordings_per_subject.png", dpi=150)
    plt.close()

    print(f"Saved figures to {FIG_DIR}/")


def main():
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load()
    report, subj_class, train_subjects, test_subjects = profile_dataset(train, test)

    with open(PROFILE_DIR / "dataset_profile.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Wrote {PROFILE_DIR / 'dataset_profile.json'}")

    make_figures(train, test, subj_class)

    # Human-readable summary to stdout
    print("\n=== PHASE 1-2 SUMMARY ===")
    print(f"Train: {report['train']['n_recordings']} recordings, {report['train']['n_subjects']} subjects")
    print(f"  class balance (recordings): {report['train']['class_counts_recordings']}")
    print(f"  class balance (subjects):   {report['train']['class_counts_subjects']}")
    print(f"  label consistent within each subject: {report['train']['label_consistent_within_subject']}")
    print(f"Test: {report['test']['n_recordings']} recordings, {report['test']['n_subjects']} subjects "
          f"(class balance: {report['test']['class_counts_recordings']}) -- PD ONLY, not usable for "
          f"healthy-vs-PD evaluation")
    print(f"Train/test subject-ID numeric overlap: {report['train_test_subject_id_overlap']['overlapping_ids']} "
          f"(NOT the same people -- separate local ID schemes, see note)")
    for name in ["train", "test"]:
        dq = report[f"{name}_data_quality"]
        print(f"{name} data quality: missing={dq['missing_values_total']}, "
              f"duplicates={dq['duplicate_rows']}, negative_feature_values={dq['n_negative_values_in_feature_cols']}, "
              f"zero_variance_cols={dq['n_zero_variance_feature_cols']}, inf_values={dq['infinite_values']}")


if __name__ == "__main__":
    main()

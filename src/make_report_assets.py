"""Generate the plots/tables referenced in the project report from experiment_results.csv."""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path("results")


def main():
    df = pd.read_csv(RESULTS_DIR / "experiment_results.csv")

    # 1. Incremental feature selection curve: best F1 per (selector, k), averaged
    #    across classifiers and SMOTE setting, plus the best single combo per k.
    best_per_k = df.groupby(["selector", "k"])["f1"].max().reset_index()

    fig, ax = plt.subplots(figsize=(9, 6))
    for selector, group in best_per_k.groupby("selector"):
        group = group.sort_values("k")
        ax.plot(group["k"], group["f1"], marker="o", label=selector.upper())
    ax.set_xlabel("Number of selected features (k)")
    ax.set_ylabel("Best F1-score across classifiers")
    ax.set_title("Incremental Feature Selection: F1-score vs. Feature Count")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "incremental_selection.png", dpi=150)
    print("Saved results/incremental_selection.png")

    # 2. Classifier comparison at each selector's best k (heatmap-style table)
    idx = df.groupby(["selector"])["f1"].idxmax()
    best_rows = df.loc[idx]
    print("\nBest configuration per selector:")
    print(best_rows[["selector", "k", "smote", "classifier", "accuracy", "precision", "recall", "f1"]]
          .to_string(index=False))

    # 3. Full classifier x selector comparison (averaged over k and smote) for a summary table
    summary = df.groupby(["selector", "classifier"])[["accuracy", "precision", "recall", "f1"]].mean().round(3)
    summary.to_csv(RESULTS_DIR / "classifier_selector_summary.csv")
    print("\nSaved results/classifier_selector_summary.csv")
    print(summary)

    # 4. SMOTE vs no-SMOTE effect
    smote_effect = df.groupby(["smote"])[["accuracy", "precision", "recall", "f1"]].mean().round(3)
    smote_effect.to_csv(RESULTS_DIR / "smote_effect_summary.csv")
    print("\nSMOTE effect (averaged across all configs):")
    print(smote_effect)


if __name__ == "__main__":
    main()

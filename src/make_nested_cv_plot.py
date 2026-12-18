"""Generate the honest model-comparison chart from nested_cv_results.csv:
mean F1 with error bars (std across the 5 outer folds) for every model,
at the winning k=150 feature count. This is the figure to use in the
report instead of a single-split bar chart, since it reflects real
subject-grouped generalization variance rather than one lucky split.
"""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path("results")


def main():
    df = pd.read_csv(RESULTS_DIR / "nested_cv_results.csv")

    for k in sorted(df["k"].unique()):
        sub = df[df["k"] == k]
        stats = sub.groupby("model")["f1"].agg(["mean", "std"]).sort_values("mean", ascending=False)

        fig, ax = plt.subplots(figsize=(8, 5))
        top2 = set(stats.index[:2])  # highlight whichever two models actually rank best
        colors = ["#2ca02c" if m in top2 else "#1f77b4" for m in stats.index]
        ax.bar(stats.index, stats["mean"], yerr=stats["std"], capsize=5, color=colors)
        ax.set_ylabel("F1-score (mean ± std over 5 subject-grouped outer folds)")
        ax.set_title(f"Model comparison under nested CV (mRMR, k={k})")
        ax.set_ylim(0.6, 1.0)
        plt.xticks(rotation=20)
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / f"nested_cv_comparison_k{k}.png", dpi=150)
        print(f"Saved results/nested_cv_comparison_k{k}.png")
        print(stats.round(3))
        print()


if __name__ == "__main__":
    main()

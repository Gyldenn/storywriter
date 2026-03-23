"""
Benchmark evaluation — scores all conditions with the classifier and makes plots.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ..models.classifier import ShakespeareClassifier


# ─── Condition display names (maps directory name → pretty label) ──────────────

CONDITION_LABELS = {
    "control_positive": "Shakespeare\n(authentic)",
    "control_negative_coarse": "Other Literature\n(coarse neg.)",
    "control_negative_fine": "Similar Style\n(fine neg.)",
    "mistral_base": "Mistral Base\n(basic prompt)",
    "mistral_base_prompt_pro": "Mistral Base\n(pro prompt)",
    "mistral_finetune": "Mistral LoRA\n(basic prompt)",
    "mistral_finetune_prompt_pro": "Mistral LoRA\n(pro prompt)",
}


def run_benchmark(
    benchmark_data: dict[str, list[str]],
    classifier: "ShakespeareClassifier",
) -> pd.DataFrame:
    """Run the classifier over all benchmark conditions and return a results DataFrame.

    Parameters
    ----------
    benchmark_data : dict[str, list[str]]
        Mapping from condition name to list of text samples.
    classifier : ShakespeareClassifier
        Trained classifier to score each sample.

    Returns
    -------
    pd.DataFrame
        Columns: ``condition``, ``text``, ``shakespeare_probability``,
        ``predicted_label``, ``predicted_label_id``.
    """
    rows = []
    for condition, texts in benchmark_data.items():
        results = classifier.predict_batch(texts)
        for text, res in zip(texts, results):
            rows.append({
                "condition": condition,
                "condition_label": CONDITION_LABELS.get(condition, condition),
                "text": text,
                "shakespeare_probability": res["shakespeare_probability"],
                "predicted_label": res["label"],
                "predicted_label_id": res["label_id"],
            })

    return pd.DataFrame(rows)


def compute_condition_stats(results_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate benchmark results by condition.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output of :func:`run_benchmark`.

    Returns
    -------
    pd.DataFrame
        Per-condition statistics: mean, std, median, % classified as Shakespeare.
    """
    stats = (
        results_df.groupby("condition")["shakespeare_probability"]
        .agg(["mean", "std", "median", "count"])
        .rename(columns={"mean": "mean_prob", "std": "std_prob", "median": "median_prob"})
        .reset_index()
    )

    pos_rate = (
        results_df.groupby("condition")["predicted_label_id"]
        .mean()
        .rename("pct_shakespeare")
        .reset_index()
    )

    stats = stats.merge(pos_rate, on="condition")
    stats["condition_label"] = stats["condition"].map(
        lambda c: CONDITION_LABELS.get(c, c)
    )
    return stats.sort_values("mean_prob", ascending=False)


def plot_benchmark_results(
    results_df: pd.DataFrame,
    save_path: str | None = None,
    figsize: tuple = (14, 6),
) -> None:
    """Plot Shakespeare probability distributions per benchmark condition.

    Creates a two-panel figure:
      - Left: Violin + strip plot of probability distributions.
      - Right: Bar chart of mean probability with error bars.

    Parameters
    ----------
    results_df : pd.DataFrame
        Output of :func:`run_benchmark`.
    save_path : str, optional
        File path to save the figure (PNG/SVG). If *None*, displays inline.
    figsize : tuple
        Figure size as ``(width, height)`` in inches.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    stats = compute_condition_stats(results_df)
    condition_order = stats["condition"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle("Shakespeare Style Benchmark — Classifier Results", fontsize=14, y=1.02)

    # ── Left: distribution violin ───────────────────────────────────────────
    ax = axes[0]
    sns.violinplot(
        data=results_df,
        x="condition",
        y="shakespeare_probability",
        order=condition_order,
        palette="muted",
        inner="quartile",
        ax=ax,
    )
    sns.stripplot(
        data=results_df,
        x="condition",
        y="shakespeare_probability",
        order=condition_order,
        color="black",
        alpha=0.4,
        size=3,
        ax=ax,
    )
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Decision threshold")
    ax.set_xticklabels(
        [CONDITION_LABELS.get(c, c) for c in condition_order],
        rotation=30,
        ha="right",
        fontsize=9,
    )
    ax.set_ylabel("Shakespeare Probability")
    ax.set_xlabel("")
    ax.set_title("Probability Distributions per Condition")
    ax.legend(fontsize=8)

    # ── Right: mean bar chart ───────────────────────────────────────────────
    ax2 = axes[1]
    ax2.bar(
        range(len(stats)),
        stats["mean_prob"],
        yerr=stats["std_prob"],
        color=sns.color_palette("muted", len(stats)),
        capsize=4,
        alpha=0.85,
    )
    ax2.axhline(0.5, color="red", linestyle="--", linewidth=1)
    ax2.set_xticks(range(len(stats)))
    ax2.set_xticklabels(
        [CONDITION_LABELS.get(c, c) for c in stats["condition"]],
        rotation=30,
        ha="right",
        fontsize=9,
    )
    ax2.set_ylabel("Mean Shakespeare Probability")
    ax2.set_title("Mean Score per Condition (± 1 std)")
    ax2.set_ylim(0, 1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    else:
        plt.show()

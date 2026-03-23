#!/usr/bin/env python3
"""
run_benchmark.py — score all benchmark conditions with the classifier
and save plots + a summary CSV.

    python scripts/run_benchmark.py
    python scripts/run_benchmark.py --save-figures --output-dir outputs/reports
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from storywriter.data.loader import load_benchmark_set
from storywriter.models.classifier import ShakespeareClassifier
from storywriter.evaluation.benchmark import run_benchmark, compute_condition_stats, plot_benchmark_results
from storywriter.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate all benchmark conditions with the Shakespeare classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--save-figures",
        action="store_true",
        help="Save benchmark plots to outputs/figures/.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for CSV and figure outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    output_dir = Path(args.output_dir or paths["outputs"]["reports"])
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = Path(paths["outputs"]["figures"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("─" * 60)
    print("StoryWriter — Benchmark Evaluation")
    print("─" * 60)

    # ── Load classifier ───────────────────────────────────────────────────────
    clf_path = paths["models"]["classifier"]
    print(f"Loading classifier from: {clf_path}")
    classifier = ShakespeareClassifier.from_pretrained(clf_path)

    # ── Load benchmark data ───────────────────────────────────────────────────
    benchmark_dir = paths["data"]["benchmark"]
    print(f"Benchmark data: {benchmark_dir}")
    benchmark_data = load_benchmark_set(benchmark_dir)

    total_samples = sum(len(v) for v in benchmark_data.values())
    print(f"Conditions: {len(benchmark_data)} | Total samples: {total_samples}\n")

    for condition, texts in benchmark_data.items():
        print(f"  {condition}: {len(texts)} samples")

    # ── Run evaluation ────────────────────────────────────────────────────────
    print("\nScoring samples...")
    results_df = run_benchmark(benchmark_data, classifier)

    # ── Summary statistics ────────────────────────────────────────────────────
    stats = compute_condition_stats(results_df)

    print("\n" + "─" * 60)
    print("BENCHMARK RESULTS")
    print("─" * 60)
    print(stats[["condition", "mean_prob", "std_prob", "pct_shakespeare", "count"]].to_string(index=False))

    # ── Save outputs ──────────────────────────────────────────────────────────
    results_csv = output_dir / "benchmark_results.csv"
    stats_csv = output_dir / "benchmark_stats.csv"
    results_df.to_csv(results_csv, index=False)
    stats.to_csv(stats_csv, index=False)
    print(f"\nResults saved: {results_csv}")
    print(f"Stats saved  : {stats_csv}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    if args.save_figures:
        fig_path = str(figures_dir / "benchmark_comparison.png")
        plot_benchmark_results(results_df, save_path=fig_path)
    else:
        plot_benchmark_results(results_df)


if __name__ == "__main__":
    main()

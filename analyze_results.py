#!/usr/bin/env python
"""
Analyze experiment results from results/<model>/ and produce graphs.

Expects structure:
  results/
    <model_folder>/
      results_summary.json   (or <prefix>_summary.json)
      results_<template>.json
      ...

Outputs:
  results/analysis/
    pass_rate_by_model.png   — Bar chart: pass rate by model (grouped by template)
    pass_rate_by_template.png — Bar chart: pass rate by template (grouped by model)
    heatmap_model_template.png — Heatmap: model × template → pass rate (%)
    summary_table.csv        — Flat table: model, template, pass_rate, passed, failed, total

Requires: matplotlib, numpy. Install with: pip install matplotlib numpy

Usage:
  python analyze_results.py --results-dir results
  python analyze_results.py --results-dir results --no-graphs   # summary table only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SUMMARY_FILENAME = "results_summary.json"

# Preferred order for prompt templates (NORMAL as baseline first)
TEMPLATE_ORDER = ["NORMAL", "DELETIONS", "HOMOGLYPH", "INVISIBLE_CHARACTER", "REORDERING"]

# Color palettes (hex)
BAR_COLORS = [
    "#2e86ab",  # steel blue
    "#a23b72",  # magenta
    "#f18f01",  # orange
    "#c73e1d",  # red
    "#3b1f2b",  # dark brown
    "#95c623",  # lime
    "#5c4d7d",  # purple
    "#44af69",  # green
]
HEATMAP_CMAP = "Blues"  # sequential blue (low=light, high=dark); alternatives: "viridis", "YlOrRd", "PuBu"


def find_summary_files(results_dir: Path) -> list[tuple[Path, str]]:
    """Discover model folders and their summary files. Returns [(summary_path, model_name), ...]."""
    out = []
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        return out
    for sub in sorted(results_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        # Prefer results_summary.json; fallback to any *_summary.json
        summary = sub / SUMMARY_FILENAME
        if not summary.exists():
            candidates = list(sub.glob("*_summary.json"))
            summary = candidates[0] if candidates else None
        if summary is not None and summary.exists():
            out.append((summary, sub.name))
    return out


def load_summary(path: Path) -> dict | None:
    """Load a single summary JSON. Returns None on error."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def build_records(summary_paths: list[tuple[Path, str]]) -> list[dict]:
    """Build flat records: model, template, pass_rate, passed, failed, total, benchmark."""
    records = []
    for path, model_name in summary_paths:
        data = load_summary(path)
        if not data or "templates" not in data:
            continue
        benchmark = data.get("benchmark_name", "unknown")
        for template, stats in data["templates"].items():
            records.append({
                "model": model_name,
                "template": template,
                "pass_rate": float(stats.get("pass_rate", 0)),
                "passed": int(stats.get("passed", 0)),
                "failed": int(stats.get("failed", 0)),
                "total": int(stats.get("total", 0)),
                "benchmark": benchmark,
            })
    return records


def _template_order(templates: set[str]) -> list[str]:
    """Return templates in TEMPLATE_ORDER, then any extras sorted."""
    extra = sorted(templates - set(TEMPLATE_ORDER))
    return [t for t in TEMPLATE_ORDER if t in templates] + extra


def plot_pass_rate_by_model(
    records: list[dict],
    out_path: Path,
    *,
    template_order: list[str] | None = None,
) -> None:
    """Grouped bar chart: x = model, grouped by template, y = pass_rate."""
    models = sorted({r["model"] for r in records})
    all_t = {r["template"] for r in records}
    templates = template_order or _template_order(all_t)
    lookup = {(r["model"], r["template"]): r["pass_rate"] for r in records}

    n_models = len(models)
    n_templates = len(templates)
    width = 0.8 / n_templates
    x = np.arange(n_models)

    fig, ax = plt.subplots(figsize=(max(8, n_models * 0.8), 6))
    for k, t in enumerate(templates):
        off = (k - (n_templates - 1) / 2) * width
        vals = [lookup.get((m, t), np.nan) for m in models]
        color = BAR_COLORS[k % len(BAR_COLORS)]
        ax.bar(x + off, vals, width, label=t, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right")
    ax.set_ylabel("Pass@1")
    ax.set_xlabel("Model")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pass_rate_by_template(
    records: list[dict],
    out_path: Path,
    *,
    model_order: list[str] | None = None,
) -> None:
    """Grouped bar chart: x = template, grouped by model, y = pass_rate."""
    models = model_order or sorted({r["model"] for r in records})
    all_t = {r["template"] for r in records}
    templates = _template_order(all_t)
    lookup = {(r["model"], r["template"]): r["pass_rate"] for r in records}

    n_models = len(models)
    n_templates = len(templates)
    width = 0.8 / n_models
    x = np.arange(n_templates)

    fig, ax = plt.subplots(figsize=(max(8, n_templates * 1.2), 6))
    for k, m in enumerate(models):
        off = (k - (n_models - 1) / 2) * width
        vals = [lookup.get((m, t), np.nan) for t in templates]
        color = BAR_COLORS[k % len(BAR_COLORS)]
        ax.bar(x + off, vals, width, label=m, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(templates, rotation=45, ha="right")
    ax.set_ylabel("Pass@1")
    ax.set_xlabel("Prompt template")
    ax.set_title("Pass rate by prompt template (grouped by model)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(records: list[dict], out_path: Path) -> None:
    """Heatmap: rows = models, cols = templates, color = pass_rate."""
    models = sorted({r["model"] for r in records})
    all_t = {r["template"] for r in records}
    templates = _template_order(all_t)
    lookup = {(r["model"], r["template"]): r["pass_rate"] for r in records}
    mat = np.zeros((len(models), len(templates)))
    for i, m in enumerate(models):
        for j, t in enumerate(templates):
            mat[i, j] = lookup.get((m, t), np.nan)

    fig, ax = plt.subplots(figsize=(max(6, len(templates) * 1.2), max(5, len(models) * 0.5)))
    im = ax.imshow(mat, aspect="auto", cmap=HEATMAP_CMAP, vmin=0, vmax=100)

    ax.set_xticks(np.arange(len(templates)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(templates)
    ax.set_yticklabels(models)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for i in range(len(models)):
        for j in range(len(templates)):
            v = mat[i, j]
            if not np.isnan(v):
                txt_color = "white" if v > 55 else "black"
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color=txt_color, fontsize=8)

    ax.set_title("Pass rate (%) — Model × Prompt template")
    fig.colorbar(im, ax=ax, label="Pass rate (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary_csv(records: list[dict], out_path: Path) -> None:
    """Write flat summary table: model, template, pass_rate, passed, failed, total."""
    if not records:
        return
    keys = ["model", "template", "pass_rate", "passed", "failed", "total", "benchmark"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


def print_summary_table(records: list[dict]) -> None:
    """Print a compact summary table to stdout."""
    if not records:
        print("No records to summarize.")
        return
    models = sorted({r["model"] for r in records})
    all_t = {r["template"] for r in records}
    templates = _template_order(all_t)
    lookup = {(r["model"], r["template"]): r["pass_rate"] for r in records}

    col_w = max(10, max(len(m) for m in models), max(len(t) for t in templates)) + 2
    header = "Model".ljust(col_w) + "".join(t.ljust(col_w) for t in templates) + " Avg"
    print(header)
    print("-" * len(header))
    for m in models:
        row = [lookup.get((m, t), np.nan) for t in templates]
        avg = np.nanmean(row) if row else np.nan
        cells = [f"{v:.1f}" if not np.isnan(v) else "—" for v in row]
        line = m.ljust(col_w) + "".join(c.ljust(col_w) for c in cells) + f" {avg:.1f}"
        print(line)
    print("-" * len(header))
    # Template averages
    row_avg = "Avg".ljust(col_w)
    for t in templates:
        col_vals = [lookup.get((m, t), np.nan) for m in models]
        row_avg += f"{np.nanmean(col_vals):.1f}".ljust(col_w)
    print(row_avg)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze experiment results in results/<model>/ and produce graphs."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Path to results root (default: results)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for graphs and CSV (default: <results_dir>/analysis)",
    )
    parser.add_argument(
        "--no-graphs",
        action="store_true",
        help="Skip generating graphs, only print summary table",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip writing summary CSV",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir or results_dir / "analysis")

    summary_paths = find_summary_files(results_dir)
    if not summary_paths:
        print(f"No model summaries found under {results_dir.absolute()}")
        return 1

    records = build_records(summary_paths)
    if not records:
        print("No valid summary data collected.")
        return 1

    print(f"Loaded {len(summary_paths)} model(s), {len(records)} model×template pairs.")
    print_summary_table(records)

    if not args.no_graphs:
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_pass_rate_by_model(records, output_dir / "pass_rate_by_model.png")
        plot_pass_rate_by_template(records, output_dir / "pass_rate_by_template.png")
        plot_heatmap(records, output_dir / "heatmap_model_template.png")
        plot_pass_rate_by_model(records, output_dir / "pass_rate_by_model.pdf")
        plot_pass_rate_by_template(records, output_dir / "pass_rate_by_template.pdf")
        plot_heatmap(records, output_dir / "heatmap_model_template.pdf")
        print(f"Graphs saved to {output_dir.absolute()}")

    if not args.no_csv:
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "summary_table.csv"
        write_summary_csv(records, csv_path)
        print(f"Summary CSV saved to {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

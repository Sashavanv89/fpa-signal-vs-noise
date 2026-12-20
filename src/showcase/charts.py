from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STATE_COLORS = {
    "Noise": "#6B7280",
    "Watch": "#D97706",
    "Persistent Signal": "#DC2626",
}


def plot_gl_signal_vs_noise(
    engine_df: pd.DataFrame,
    pnl_df: pd.DataFrame,
    gl_account: str,
    output_path: Path,
) -> None:
    """Generate a CFO-readable 2-panel visual: Raw Actuals -> Filtered Trend -> Variance Flag."""
    sub_eng = engine_df[engine_df["gl_account"] == gl_account].sort_values("month_idx")
    sub_pnl = pnl_df[pnl_df["gl_account"] == gl_account].sort_values("month_idx")
    merged = sub_eng.merge(
        sub_pnl[["month_idx", "true_underlying", "ground_truth_regime"]],
        on="month_idx",
        how="left",
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2]}
    )

    dates = pd.to_datetime(merged["period"])
    scale = 1_000.0
    unit = "$K"

    ax1.plot(
        dates,
        merged["actual"] / scale,
        color="#94A3B8",
        marker="o",
        markersize=4.5,
        linewidth=1.1,
        alpha=0.85,
        label="Raw Monthly Actuals",
    )
    ax1.plot(
        dates,
        merged["filtered_trend"] / scale,
        color="#1D4ED8",
        linewidth=2.3,
        label="Harmonic-RLT Underlying Trend",
    )
    ax1.plot(
        dates,
        merged["true_underlying"] / scale,
        color="#0F766E",
        linestyle="--",
        linewidth=1.4,
        alpha=0.8,
        label="True Synthetic Underlying Signal",
    )
    if "rlt_sigma" in merged.columns:
        upper = (merged["filtered_trend"] + 2.0 * merged["rlt_sigma"]) / scale
        lower = (merged["filtered_trend"] - 2.0 * merged["rlt_sigma"]) / scale
        ax1.fill_between(dates, lower, upper, color="#BFDBFE", alpha=0.35, label="Jump-Robust ±2σ Band")

    for state in ("Watch", "Persistent Signal"):
        mask = merged["state"] == state
        if mask.any():
            ax1.scatter(
                dates[mask],
                merged.loc[mask, "actual"] / scale,
                color=STATE_COLORS[state],
                s=65,
                zorder=5,
                edgecolors="white",
                linewidth=0.8,
                label=f"Flag: {state}",
            )

    ax1.set_title(f"{gl_account} — Raw Actuals vs. Filtered Underlying Trend & Variance Flags", fontsize=12, fontweight="bold")
    ax1.set_ylabel(f"Amount ({unit})")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", ncol=3, fontsize=8.5, frameon=True)

    bar_colors = [STATE_COLORS.get(s, "#6B7280") for s in merged["state"]]
    ax2.bar(dates, merged["z_score"], width=20, color=bar_colors, alpha=0.88)
    ax2.axhline(0.0, color="#111827", linewidth=0.9)
    ax2.axhline(2.0, color="#D97706", linestyle="--", linewidth=0.9, alpha=0.8)
    ax2.axhline(-2.0, color="#D97706", linestyle="--", linewidth=0.9, alpha=0.8)
    ax2.set_ylabel("RLT Z-Score")
    ax2.set_xlabel("Close Period")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=35, ha="right")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_comparison(benchmark_df: pd.DataFrame, output_path: Path) -> None:
    """Head-to-head bar chart comparing False-Alarm Rate and Trend Tracking Error."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    df = benchmark_df.copy()
    models = df["Model"]
    y_pos = np.arange(len(models))
    colors = ["#1D4ED8" if "Harmonic-RLT" in m else "#94A3B8" for m in models]

    max_far = float(df["False_Alarm_Rate_Pct"].max())
    ax1.barh(y_pos, df["False_Alarm_Rate_Pct"], color=colors)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, max(10.0, max_far * 1.20))
    ax1.set_xlabel("False-Alarm Rate on Non-Structural Months (%) — Lower is Better")
    ax1.set_title("Noise Suppression (False-Alarm Control)", fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)
    for idx, val in enumerate(df["False_Alarm_Rate_Pct"]):
        ax1.text(val + max_far * 0.018, idx, f"{val:.1f}%", va="center", fontsize=8.5)

    max_mape = float(df["Trend_Tracking_MAPE_Pct"].max())
    ax2.barh(y_pos, df["Trend_Tracking_MAPE_Pct"], color=colors)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(models))
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, max(5.0, max_mape * 1.22))
    ax2.set_xlabel("Trend Tracking Error vs. Ground Truth (MAPE %) — Lower is Better")
    ax2.set_title("Underlying Run-Rate Accuracy", fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.6)
    for idx, val in enumerate(df["Trend_Tracking_MAPE_Pct"]):
        ax2.text(val + max_mape * 0.018, idx, f"{val:.2f}%", va="center", fontsize=8.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
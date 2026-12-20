from __future__ import annotations

import numpy as np
import pandas as pd


def compute_benchmark_summary(
    eval_df: pd.DataFrame,
    pnl_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare all models head-to-head on false alarms, spike resilience, latency, and trend tracking."""
    merged = eval_df.merge(
        pnl_df[[
            "month_idx", "gl_account", "true_underlying",
            "is_structural_shift", "is_timing_spike",
        ]],
        on=["month_idx", "gl_account"],
        how="left",
    )

    step_start = int(events_df.loc[events_df["event_type"] == "Step-Change", "month_idx"].iloc[0])
    drift_start = int(events_df.loc[events_df["event_type"] == "Gradual Drift", "month_idx"].iloc[0])

    rows: list[dict] = []
    for model_name, grp in merged.groupby("model", sort=False):
        non_structural = grp[~grp["is_structural_shift"]]
        timing_spikes = grp[grp["is_timing_spike"]]
        structural = grp[grp["is_structural_shift"]]

        false_alarms = int((non_structural["state"] == "Persistent Signal").sum())
        false_alarm_rate = false_alarms / max(1, len(non_structural))

        spike_false_signals = int((timing_spikes["state"] == "Persistent Signal").sum())
        spike_rejection_rate = 1.0 - (spike_false_signals / max(1, len(timing_spikes)))

        structural_recall = float((structural["state"] == "Persistent Signal").mean())

        # Detection latency (months after onset until Persistent Signal fires; NaN if missed)
        frt_hits = grp[
            (grp["gl_account"] == "Freight & Logistics")
            & (grp["month_idx"] >= step_start)
            & (grp["state"] == "Persistent Signal")
        ]["month_idx"]
        step_latency = float(frt_hits.iloc[0] - step_start) if not frt_hits.empty else np.nan

        ot_hits = grp[
            (grp["gl_account"] == "Overtime Labor")
            & (grp["month_idx"] >= drift_start)
            & (grp["state"] == "Persistent Signal")
        ]["month_idx"]
        drift_latency = float(ot_hits.iloc[0] - drift_start) if not ot_hits.empty else np.nan

        # Percentage MAE vs hidden ground-truth underlying signal (scale-invariant across GL lines)
        trend_mape = float(
            np.mean(np.abs(grp["filtered_trend"] - grp["true_underlying"]) / np.abs(grp["true_underlying"]))
        )

        rows.append({
            "Model": model_name,
            "False_Alarms_Count": false_alarms,
            "False_Alarm_Rate_Pct": round(false_alarm_rate * 100.0, 1),
            "Spike_Rejection_Pct": round(spike_rejection_rate * 100.0, 1),
            "Structural_Recall_Pct": round(structural_recall * 100.0, 1),
            "Step_Detection_Latency_Mo": step_latency,
            "Drift_Detection_Latency_Mo": drift_latency,
            "Trend_Tracking_MAPE_Pct": round(trend_mape * 100.0, 2),
        })

    return pd.DataFrame(rows).sort_values(
        by=["False_Alarm_Rate_Pct", "Trend_Tracking_MAPE_Pct"],
        ascending=[True, True],
    ).reset_index(drop=True)
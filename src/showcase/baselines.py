from __future__ import annotations

import numpy as np
import pandas as pd


def _classify_from_z(z_history: list[float], watch_z: float = 1.75, signal_z: float = 2.25) -> str:
    """Standard FP&A baseline classification rule from causal standardized residuals."""
    z_curr = z_history[-1]
    if abs(z_curr) >= signal_z:
        return "Persistent Signal"
    if len(z_history) >= 2 and abs(z_curr) >= watch_z and abs(z_history[-2]) >= watch_z:
        if np.sign(z_curr) == np.sign(z_history[-2]):
            return "Persistent Signal"
    if abs(z_curr) >= watch_z:
        return "Watch"
    return "Noise"


def run_moving_average_baseline(
    series_df: pd.DataFrame,
    window: int,
    warmup_months: int,
) -> pd.DataFrame:
    """Strictly causal trailing k-month Moving Average variance filter."""
    y = series_df["actual"].to_numpy(dtype=float)
    n = len(y)
    rows: list[dict] = []
    z_hist: list[float] = []

    for t in range(warmup_months, n):
        hist = y[:t]
        baseline = float(np.mean(hist[-window:]))
        # Historical 1-step MA errors for standard deviation
        errs = [y[i] - np.mean(y[max(0, i - window):i]) for i in range(window, t)]
        sigma = float(np.std(errs, ddof=1)) if len(errs) > 1 else 1.0
        sigma = max(sigma, 1e-6)
        var_amt = float(y[t] - baseline)
        z_val = var_amt / sigma
        z_hist.append(z_val)

        rows.append({
            "model": f"Trailing MA-{window}",
            "month_idx": int(series_df["month_idx"].iloc[t]),
            "period": series_df["period"].iloc[t],
            "gl_account": series_df["gl_account"].iloc[t],
            "actual": float(y[t]),
            "filtered_trend": baseline,
            "variance_amt": var_amt,
            "variance_pct": var_amt / abs(baseline) if abs(baseline) > 1e-6 else 0.0,
            "z_score": z_val,
            "state": _classify_from_z(z_hist),
        })

    return pd.DataFrame(rows)


def run_static_materiality_baseline(
    series_df: pd.DataFrame,
    warmup_months: int,
) -> pd.DataFrame:
    """Traditional close-review rule: static ±% AND ±$ variance vs. trailing 12M average."""
    y = series_df["actual"].to_numpy(dtype=float)
    mat_pct = float(series_df["materiality_pct"].iloc[0])
    mat_amt = float(series_df["materiality_amt"].iloc[0])
    n = len(y)
    rows: list[dict] = []

    for t in range(warmup_months, n):
        baseline = float(np.mean(y[max(0, t - 12):t]))
        var_amt = float(y[t] - baseline)
        var_pct = var_amt / abs(baseline) if abs(baseline) > 1e-6 else 0.0

        breach_full = (abs(var_pct) >= mat_pct) and (abs(var_amt) >= mat_amt)
        breach_half = (abs(var_pct) >= 0.7 * mat_pct) and (abs(var_amt) >= 0.7 * mat_amt)
        state = "Persistent Signal" if breach_full else ("Watch" if breach_half else "Noise")

        rows.append({
            "model": "Static Materiality (±% & ±$)",
            "month_idx": int(series_df["month_idx"].iloc[t]),
            "period": series_df["period"].iloc[t],
            "gl_account": series_df["gl_account"].iloc[t],
            "actual": float(y[t]),
            "filtered_trend": baseline,
            "variance_amt": var_amt,
            "variance_pct": var_pct,
            "z_score": var_pct / mat_pct,
            "state": state,
        })

    return pd.DataFrame(rows)


def run_ses_baseline(
    series_df: pd.DataFrame,
    warmup_months: int,
    alpha: float = 0.25,
) -> pd.DataFrame:
    """Strictly causal Simple Exponential Smoothing baseline."""
    y = series_df["actual"].to_numpy(dtype=float)
    n = len(y)
    level = float(y[0])
    errs: list[float] = []
    z_hist: list[float] = []
    rows: list[dict] = []

    for t in range(1, n):
        pred = level
        err = float(y[t] - pred)
        if t >= warmup_months:
            sigma = float(np.std(errs, ddof=1)) if len(errs) > 1 else 1.0
            sigma = max(sigma, 1e-6)
            z_val = err / sigma
            z_hist.append(z_val)
            rows.append({
                "model": "Simple Exp. Smoothing (SES)",
                "month_idx": int(series_df["month_idx"].iloc[t]),
                "period": series_df["period"].iloc[t],
                "gl_account": series_df["gl_account"].iloc[t],
                "actual": float(y[t]),
                "filtered_trend": pred,
                "variance_amt": err,
                "variance_pct": err / abs(pred) if abs(pred) > 1e-6 else 0.0,
                "z_score": z_val,
                "state": _classify_from_z(z_hist),
            })
        errs.append(err)
        level = alpha * y[t] + (1.0 - alpha) * level

    return pd.DataFrame(rows)


def run_damped_holt_baseline(
    series_df: pd.DataFrame,
    warmup_months: int,
    alpha: float = 0.25,
    beta: float = 0.10,
    phi: float = 0.85,
) -> pd.DataFrame:
    """Strictly causal Damped-Trend Holt baseline."""
    y = series_df["actual"].to_numpy(dtype=float)
    n = len(y)
    level = float(y[0])
    trend = float(y[1] - y[0]) if n > 1 else 0.0
    errs: list[float] = []
    z_hist: list[float] = []
    rows: list[dict] = []

    for t in range(1, n):
        pred = level + phi * trend
        err = float(y[t] - pred)
        if t >= warmup_months:
            sigma = float(np.std(errs, ddof=1)) if len(errs) > 1 else 1.0
            sigma = max(sigma, 1e-6)
            z_val = err / sigma
            z_hist.append(z_val)
            rows.append({
                "model": "Damped-Trend Holt",
                "month_idx": int(series_df["month_idx"].iloc[t]),
                "period": series_df["period"].iloc[t],
                "gl_account": series_df["gl_account"].iloc[t],
                "actual": float(y[t]),
                "filtered_trend": pred,
                "variance_amt": err,
                "variance_pct": err / abs(pred) if abs(pred) > 1e-6 else 0.0,
                "z_score": z_val,
                "state": _classify_from_z(z_hist),
            })
        errs.append(err)
        prev_level = level
        level = alpha * y[t] + (1.0 - alpha) * (level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend

    return pd.DataFrame(rows)


def run_all_baselines(pnl_df: pd.DataFrame, warmup_months: int = 24) -> pd.DataFrame:
    """Run all 6 FP&A baselines causally across every GL account."""
    outputs: list[pd.DataFrame] = []
    for _, grp in pnl_df.groupby("gl_account", sort=False):
        grp = grp.sort_values("month_idx").reset_index(drop=True)
        outputs.extend([
            run_moving_average_baseline(grp, window=3, warmup_months=warmup_months),
            run_moving_average_baseline(grp, window=6, warmup_months=warmup_months),
            run_moving_average_baseline(grp, window=12, warmup_months=warmup_months),
            run_static_materiality_baseline(grp, warmup_months=warmup_months),
            run_ses_baseline(grp, warmup_months=warmup_months),
            run_damped_holt_baseline(grp, warmup_months=warmup_months),
        ])
    return pd.concat(outputs, ignore_index=True)
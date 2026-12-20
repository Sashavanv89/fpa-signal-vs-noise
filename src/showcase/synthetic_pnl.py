from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_pnl(
    n_months: int = 60,
    start_date: str = "2022-01-01",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a deterministic synthetic monthly P&L testbed with known ground truth.

    Supports both the primary 60-month evaluation and a 36-month short-history stress test.
    Returns:
        pnl_df: Monthly ledger with actuals, true underlying signal, and ground-truth labels.
        events_df: Structured event catalog documenting injected spikes, step-changes, and drifts.
    """
    if n_months not in (36, 60):
        raise ValueError("Prototype testbed supports n_months=60 (standard) or n_months=36 (short stress test).")

    rng = np.random.default_rng(seed)
    periods = pd.date_range(start=start_date, periods=n_months, freq="MS")
    t = np.arange(n_months, dtype=float)
    cal_month = periods.month.to_numpy()

    # Scale event timestamps cleanly for 60-month vs 36-month horizons
    if n_months == 60:
        rev_pf, rev_pb, rev_spike = 30, 31, 48
        frt_spike, frt_step = 29, 41
        ot_spike, ot_drift_start = 27, 37
        reb_spike = 45
        mnt_spikes = [(28, 0.75), (43, 0.95), (54, 0.65)]
    else:
        rev_pf, rev_pb, rev_spike = 20, 21, 30
        frt_spike, frt_step = 19, 26
        ot_spike, ot_drift_start = 18, 23
        reb_spike = 29
        mnt_spikes = [(20, 0.75), (31, 0.90)]

    records: list[dict] = []
    events: list[dict] = []

    # 1. Revenue: strong 12m seasonality, gentle growth, pull-forward/payback pair + 1 spike
    rev_level = 1_200_000.0 * (1.0 + 0.0035 * t)
    rev_seas = rev_level * (0.11 * np.sin(2 * np.pi * (cal_month - 3) / 12.0) - 0.03 * np.cos(4 * np.pi * cal_month / 12.0))
    rev_true = rev_level + rev_seas
    rev_noise = rng.normal(0.0, 0.022 * rev_level)
    rev_shock = np.zeros(n_months)
    rev_shock[rev_pf] = 0.16 * rev_level[rev_pf]
    rev_shock[rev_pb] = -0.15 * rev_level[rev_pb]
    rev_shock[rev_spike] = 0.14 * rev_level[rev_spike]
    rev_actual = rev_true + rev_noise + rev_shock

    events.extend([
        {"gl_account": "Revenue", "month_idx": rev_pf, "event_type": "Timing Pull-Forward", "magnitude": "+16%"},
        {"gl_account": "Revenue", "month_idx": rev_pb, "event_type": "Timing Payback", "magnitude": "-15%"},
        {"gl_account": "Revenue", "month_idx": rev_spike, "event_type": "Timing Spike", "magnitude": "+14%"},
    ])

    for i in range(n_months):
        regime = "Timing Spike" if i in (rev_pf, rev_pb, rev_spike) else "Normal"
        records.append({
            "month_idx": i,
            "period": periods[i],
            "gl_account": "Revenue",
            "account_type": "Revenue",
            "materiality_pct": 0.10,
            "materiality_amt": 85_000.0,
            "actual": float(rev_actual[i]),
            "true_underlying": float(rev_true[i]),
            "true_deseasonalized": float(rev_level[i]),
            "ground_truth_regime": regime,
            "is_structural_shift": False,
            "is_timing_spike": i in (rev_pf, rev_pb, rev_spike),
        })

    # 2. Freight & Logistics: mild seasonality, 1 expedite spike, 1 permanent +15% step-change
    frt_base = np.full(n_months, 145_000.0)
    frt_step_vec = np.where(t >= frt_step, 22_000.0, 0.0)
    frt_level = frt_base + frt_step_vec
    frt_seas = frt_base * (0.06 * np.sin(2 * np.pi * (cal_month - 4) / 12.0))
    frt_true = frt_level + frt_seas
    frt_noise = rng.normal(0.0, 4_200.0, size=n_months)
    frt_shock = np.zeros(n_months)
    frt_shock[frt_spike] = 36_000.0
    frt_actual = frt_true + frt_noise + frt_shock

    events.extend([
        {"gl_account": "Freight & Logistics", "month_idx": frt_spike, "event_type": "Expedite Spike", "magnitude": "+$36K"},
        {"gl_account": "Freight & Logistics", "month_idx": frt_step, "event_type": "Step-Change", "magnitude": "+$22K/mo (+15%)"},
    ])

    for i in range(n_months):
        is_step_window = frt_step <= i <= min(n_months - 1, frt_step + 5)
        regime = "Step-Change" if is_step_window else ("Timing Spike" if i == frt_spike else "Normal")
        records.append({
            "month_idx": i,
            "period": periods[i],
            "gl_account": "Freight & Logistics",
            "account_type": "Expense",
            "materiality_pct": 0.10,
            "materiality_amt": 12_000.0,
            "actual": float(frt_actual[i]),
            "true_underlying": float(frt_true[i]),
            "true_deseasonalized": float(frt_level[i]),
            "ground_truth_regime": regime,
            "is_structural_shift": is_step_window,
            "is_timing_spike": i == frt_spike,
        })

    # 3. Overtime Labor: mild seasonality, 1 isolated spike, 1 gradual compounding drift
    ot_base = np.full(n_months, 68_000.0)
    drift_months = np.maximum(0.0, t - ot_drift_start + 1.0)
    ot_level = ot_base * ((1.015) ** drift_months)
    ot_seas = ot_base * (0.05 * np.cos(2 * np.pi * (cal_month - 11) / 12.0))
    ot_true = ot_level + ot_seas
    ot_noise = rng.normal(0.0, 2_200.0, size=n_months)
    ot_shock = np.zeros(n_months)
    ot_shock[ot_spike] = 20_500.0
    ot_actual = ot_true + ot_noise + ot_shock

    events.extend([
        {"gl_account": "Overtime Labor", "month_idx": ot_spike, "event_type": "Rush-Order Spike", "magnitude": "+$20.5K"},
        {"gl_account": "Overtime Labor", "month_idx": ot_drift_start, "event_type": "Gradual Drift", "magnitude": "+1.5%/mo compounding"},
    ])

    for i in range(n_months):
        is_drift = i >= ot_drift_start
        regime = "Gradual Drift" if is_drift else ("Timing Spike" if i == ot_spike else "Normal")
        records.append({
            "month_idx": i,
            "period": periods[i],
            "gl_account": "Overtime Labor",
            "account_type": "Expense",
            "materiality_pct": 0.10,
            "materiality_amt": 6_500.0,
            "actual": float(ot_actual[i]),
            "true_underlying": float(ot_true[i]),
            "true_deseasonalized": float(ot_level[i]),
            "ground_truth_regime": regime,
            "is_structural_shift": is_drift,
            "is_timing_spike": i == ot_spike,
        })

    # 4. Customer Rebates: strong quarterly accrual cadence + 1 true-up spike (no structural shift)
    reb_level = np.full(n_months, 52_000.0)
    # Exact zero-mean quarterly wave: Q-end months (3,6,9,12) = +16K, off-months = -8K
    reb_seas = np.where(cal_month % 3 == 0, 16_000.0, -8_000.0)
    reb_true = reb_level + reb_seas
    reb_noise = rng.normal(0.0, 2_100.0, size=n_months)
    reb_shock = np.zeros(n_months)
    reb_shock[reb_spike] = 24_000.0
    reb_actual = reb_true + reb_noise + reb_shock

    events.append({
        "gl_account": "Customer Rebates",
        "month_idx": reb_spike,
        "event_type": "True-Up Spike",
        "magnitude": "+$24K",
    })

    for i in range(n_months):
        regime = "Timing Spike" if i == reb_spike else "Normal"
        records.append({
            "month_idx": i,
            "period": periods[i],
            "gl_account": "Customer Rebates",
            "account_type": "Contra-Revenue",
            "materiality_pct": 0.12,
            "materiality_amt": 6_000.0,
            "actual": float(reb_actual[i]),
            "true_underlying": float(reb_true[i]),
            "true_deseasonalized": float(reb_level[i]),
            "ground_truth_regime": regime,
            "is_structural_shift": False,
            "is_timing_spike": i == reb_spike,
        })

    # 5. Maintenance & Repairs: heavy-tailed breakdowns, zero structural shift (leptokurtic stress case)
    mnt_level = np.full(n_months, 48_000.0)
    mnt_true = mnt_level.copy()
    # Student-t heavy-tailed background noise
    mnt_noise = rng.standard_t(df=4, size=n_months) * 2_600.0
    mnt_shock = np.zeros(n_months)
    spike_indices = set()
    for idx, pct in mnt_spikes:
        mnt_shock[idx] = pct * mnt_level[idx]
        spike_indices.add(idx)
        events.append({
            "gl_account": "Maintenance & Repairs",
            "month_idx": idx,
            "event_type": "Equipment Breakdown",
            "magnitude": f"+{int(pct * 100)}%",
        })
    mnt_actual = np.maximum(15_000.0, mnt_true + mnt_noise + mnt_shock)

    for i in range(n_months):
        regime = "Timing Spike" if i in spike_indices else "Normal"
        records.append({
            "month_idx": i,
            "period": periods[i],
            "gl_account": "Maintenance & Repairs",
            "account_type": "Expense",
            "materiality_pct": 0.15,
            "materiality_amt": 7_500.0,
            "actual": float(mnt_actual[i]),
            "true_underlying": float(mnt_true[i]),
            "true_deseasonalized": float(mnt_level[i]),
            "ground_truth_regime": regime,
            "is_structural_shift": False,
            "is_timing_spike": i in spike_indices,
        })

    return pd.DataFrame(records), pd.DataFrame(events)
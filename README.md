# FP&A Signal vs. Noise: Monthly P&L Variance Intelligence

## The Business Problem
During monthly close, FP&A teams burn hours chasing P&L variances that are pure timing noise—quarter-end revenue pull-forwards, predictable quarterly rebate accruals, and one-off equipment breakdowns. Meanwhile, static materiality rules ($\pm 10\%$ / $\pm \$X$) cry wolf constantly, and trailing moving averages adapt too slowly when a real carrier rate reset or chronic overtime creep begins eroding margin.

## Methodology (Conceptual Overview)
Adapted from my MBA thesis (*Harmonic and Statistical Synthesis*, Edgewood University, 2025), this framework replaces destructive outlier clipping ($\pm 3\sigma$ trimming) with a non-destructive three-stage causal pipeline:

1. **Jump-Robust Harmonic Seasonality Isolation:** Extracts recurring annual and quarterly cadences using Laplace-weighted estimation so isolated spikes do not corrupt seasonal factors.
2. **Boundary-Stabilized Spectral Low-Pass Filtering:** Smooths high-frequency monthly noise while stabilizing right-edge (current close) distortion and avoiding Gibbs ringing around structural shifts.
3. **Jump-Robust Realized Laplace Volatility & Velocity Diagnostics:** Bounds heavy-tailed shocks probabilistically rather than deleting observations, feeding jump-robust dispersion bands and trend velocity into a 3-tier executive scorecard (**Noise**, **Watch**, **Persistent Signal**) across five operational regimes.

> **IP & Data Governance:** All P&L data in this repository is 100% synthetic. Core transform calibration, boundary stabilization, and scoring code are maintained in a separate private repository. This public showcase contains the synthetic testbed, legacy FP&A baselines, causal evaluation harness, and executive outputs.

---

## 60-Month Causal Benchmark Results (Zero Future Look-Ahead)

Every model was evaluated strictly causally (expanding window: 24-month warm-up, 36 months scored) across five synthetic GL accounts containing seasonality, pull-forward/payback timing spikes, heavy-tailed maintenance breakdowns, one permanent carrier step-change, and one compounding overtime drift:

| Model | False Alarms | False-Alarm Rate | Spike Rejection | Structural Recall | Step Latency (Mo) | Drift Latency (Mo) | Trend Tracking MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Harmonic-RLT (Thesis Engine)** | **4** | **2.6%** | **88.9%** | **37.9%** | 1.0 | **6.0** | **4.81%** |
| Trailing MA-12 | 6 | 4.0% | 33.3% | 31.0% | 0.0 | 9.0 | 9.37% |
| Simple Exp. Smoothing (SES) | 6 | 4.0% | 33.3% | 13.8% | 0.0 | 19.0 | 9.53% |
| Damped-Trend Holt | 6 | 4.0% | 33.3% | 10.3% | 0.0 | 19.0 | 9.73% |
| Trailing MA-6 | 6 | 4.0% | 33.3% | 13.8% | 0.0 | 19.0 | 9.81% |
| Trailing MA-3 | 7 | 4.6% | 22.2% | 6.9% | 0.0 | 19.0 | 9.31% |
| Static Materiality (±% & ±$) | 58 | 38.4% | 22.2% | 55.2% | 0.0 | 5.0 | 9.37% |

![60-Month Benchmark Comparison](artifacts/figures/benchmark_comparison_60m.png)

---

## Sample Executive Output ("CFO Translation Layer")

| GL Account | Variance ($) | 6M Velocity ($/mo) | RLT Z-Score | Status | Diagnostic Regime |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Revenue | -$23,622 | -$1,597 | -0.63σ | Noise | Normal Band |
| Freight & Logistics | -$3,904 | +$1,356 | -0.85σ | Noise | Timing Reversal |
| **Overtime Labor** | **+$1,466** | **+$2,675** | **+0.70σ** | **Persistent Signal** | **Compounding Drift** |
| Customer Rebates | +$2,891 | -$702 | +0.71σ | Noise | Normal Band |
| Maintenance & Repairs | +$8,827 | -$1,911 | +1.63σ | Noise | Normal Band |

### Diagnostic Visuals: Raw Actuals → Filtered Underlying Trend → Variance Flag

**Freight & Logistics** *(Isolates expedite spike without crying wolf; confirms permanent carrier step-change)*
![Freight Diagnostics](artifacts/figures/freight_logistics_signal.png)

**Overtime Labor** *(Suppresses isolated rush spike; flags sustained +1.5%/mo compounding creep)*
![Overtime Diagnostics](artifacts/figures/overtime_labor_signal.png)

**Maintenance & Repairs** *(Heavy-tailed equipment breakdowns absorbed via Realized Laplace volatility)*
![Maintenance Diagnostics](artifacts/figures/maintenance_repairs_signal.png)

---

## Reproducing the Public Testbed & Quarto Brief
```bash
pip install -e .
quarto render report/executive_variance_brief.qmd
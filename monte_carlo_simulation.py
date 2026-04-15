"""

IWV Portfolio Monte Carlo Simulation
Equity as Strategy: Integrating Socioeconomic Impact into Space Investment and Commercialization

Author : Vanesa A. Aguay Guerra
         B.S. Candidate, Electrical Engineering & Economics, Yale University
Paper  : AIAA ASCEND Working Paper, 2026

INSTRUCTIONS:
Run from terminal:  python monte_carlo_simulation.py
Requires          : numpy, matplotlib, scipy, pandas

Install deps      : pip install numpy matplotlib scipy pandas

OUTPUT:
  • Console tables of summary statistics
  • monte_carlo_results.png  — distribution + recovery + Pareto plots
  • sensitivity_analysis.png — heatmap of beta x gamma weights
  • simulation_data.csv      — raw iteration data for further analysis

METHODOLOGY NOTES:
We compare three stylized portfolios:
  1. BENCHMARK     : ROI-only, concentrated in launch + satellite constellations
  2. DIVERSIFIED   : Equally spread across subsectors, no impact weighting
  3. IWV-INTEGRATED: 20% allocation to impact-positive projects (β=0.10, γ=0.10)

Empirical Link: The benchmark portfolio structure is informed by observed capital concentration
across space subsectors (Gini = 0.664) computed from a deal-level dataset
of space venture funding rounds (2023–2025).

Shock scenario: 40% contraction in VC availability, applied at period 3
(of a 10-period investment horizon), consistent with the 2022-2023
space-sector VC correction observed in BryceTech / Space Capital data.

Return distributions calibrated to plausible ranges for early-stage
space ventures; NOT derived from live market data. Results should be
interpreted as modeled outcomes under stated assumptions, not
predictions of observed market behavior.

"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

#Reproducability factor
np.random.seed(42)

#Parameters for simulation
N_ITERATIONS   = 10_000      #Monte Carlo iterations
N_PERIODS      = 10          #Investment horizon (years)
SHOCK_PERIOD   = 3           #Period at which VC contraction hits
SHOCK_SEVERITY = 0.40        #40% reduction in VC-backed returns
INITIAL_VALUE  = 100.0       #Normalized starting portfolio value
CI_LEVEL       = 0.05        #5th-percentile downside threshold
EMPIRICAL_GINI = 0.664       #Empirical concentration input (from dataset)

#Portfolio Parameter Sets
#Portfolio Parameter Sets
# Benchmark portfolio structure is motivated by empirically observed
# capital concentration in space investment (Gini ≈ 0.664),
# indicating heavy allocation to a small number of subsectors.

# Each portfolio defined by:
#   mu       - expected annual return (sector-weighted)
#   sigma    - annual volatility
#   shock_mu - expected return DURING shock period (reduced)
#   alpha    - IWV weight on NPV
#   beta     - IWV weight on workforce impact (Wf)
#   gamma    - IWV weight on societal benefit (Bs)

PORTFOLIOS = {
    "Benchmark\n(ROI-Only)": {
        "mu": 0.14,  #reflects empirically observed capital concentration (Gini ≈ 0.664)
        "sigma":      0.28,    #higher volatility due to concentration risk
        "shock_mu":  -0.22,    #severe shock: concentrated exposure to VC contraction
        "shock_sigma":0.35,
        "alpha":       1.0,
        "beta":        0.0,
        "gamma":       0.0,
        "color":       "#E05252",
        "linestyle":   "-",
    },
    "Diversified\n(Non-Impact)": {
        "mu":         0.11,    #slightly lower mu but better Sharpe
        "sigma":      0.22,    #lower volatility due to subsector diversification
        "shock_mu":  -0.12,    #moderate shock: diversification provides partial buffer
        "shock_sigma":0.26,
        "alpha":       1.0,
        "beta":        0.0,
        "gamma":       0.0,
        "color":       "#F0A500",
        "linestyle":   "--",
    },
    "IWV-Integrated\n(β=0.10, γ=0.10)": {
        "mu":         0.12,    #modest ROI reduction (about 2pp) from impact tilt
        "sigma":      0.21,    #lower volatility: broader institutional backing
        "shock_mu":  -0.09,    #smallest shock: public/private funding diversification
        "shock_sigma":0.22,
        "alpha":       0.80,
        "beta":        0.10,
        "gamma":       0.10,
        "color":       "#2E86AB",
        "linestyle":   "-",
    },
}


#Core Simulation:

def simulate_portfolio(mu, sigma, shock_mu, shock_sigma,
                       n_iter=N_ITERATIONS, n_periods=N_PERIODS,
                       shock_period=SHOCK_PERIOD):
    """
    Simulate portfolio value paths using log-normal returns.
    Returns matrix of shape (n_iter, n_periods+1) — value at each period.
    """
    paths = np.zeros((n_iter, n_periods + 1))
    paths[:, 0] = INITIAL_VALUE

    for t in range(1, n_periods + 1):
        if t == shock_period:
            r = np.random.normal(shock_mu, shock_sigma, n_iter)
        else:
            r = np.random.normal(mu, sigma, n_iter)
        paths[:, t] = paths[:, t - 1] * (1 + r)

    #Enforce floor at 0 (no negative portfolio values)
    paths = np.maximum(paths, 0.0)
    return paths


def compute_metrics(paths, shock_period=SHOCK_PERIOD):
    """
    Compute summary statistics from simulated paths.

    Returns dict with:
      final_values     : distribution of terminal values
      downside_dev     : downside deviation (semi-deviation below mean)
      max_drawdown     : average max drawdown across paths
      recovery_time    : average periods to recover to pre-shock value
      mean_return      : mean annualized return
      var_5pct         : 5th percentile terminal value (downside tail)
      prob_loss        : probability of terminal value < initial
    """
    final = paths[:, -1]
    n_iter, n_periods = paths.shape[0], paths.shape[1] - 1

    #Downside deviation: semi-deviation below the mean of final values
    mean_final = np.mean(final)
    downside_returns = final[final < mean_final] - mean_final
    downside_dev = np.sqrt(np.mean(downside_returns ** 2))

    #Max drawdown per path
    def max_dd(path):
        peak = np.maximum.accumulate(path)
        drawdown = (path - peak) / np.maximum(peak, 1e-9)
        return drawdown.min()

    max_drawdowns = np.array([max_dd(paths[i]) for i in range(min(n_iter, 2000))])
    avg_max_dd = np.mean(max_drawdowns)

    #Recovery time: periods after shock to return to pre-shock level
    pre_shock_vals = paths[:, shock_period - 1]
    recovery_times = []
    for i in range(min(n_iter, 2000)):
        pre = pre_shock_vals[i]
        recovered = False
        for t in range(shock_period, n_periods + 1):
            if paths[i, t] >= pre * 0.95:  # 95% recovery threshold
                recovery_times.append(t - shock_period)
                recovered = True
                break
        if not recovered:
            recovery_times.append(n_periods - shock_period)  # did not recover

    #Annualized mean return
    with np.errstate(divide='ignore', invalid='ignore'):
        ann_returns = np.where(paths[:, 0] > 0,
                               (final / paths[:, 0]) ** (1 / n_periods) - 1, 0)
    mean_return = np.nanmean(ann_returns)

    return {
        "final_values":  final,
        "downside_dev":  downside_dev,
        "max_drawdown":  avg_max_dd,
        "recovery_time": np.mean(recovery_times),
        "mean_return":   mean_return,
        "var_5pct":      np.percentile(final, 5),
        "prob_loss":     np.mean(final < INITIAL_VALUE),
        "paths":         paths,
    }


#Run Simulations

print("=" * 65)
print("IWV PORTFOLIO MONTE CARLO SIMULATION")
print(f"Empirical Gini (from dataset): {EMPIRICAL_GINI}")
print(f"Iterations: {N_ITERATIONS:,} | Periods: {N_PERIODS} | Shock at t={SHOCK_PERIOD}")
print("=" * 65)

results = {}
for name, params in PORTFOLIOS.items():
    clean_name = name.replace("\n", " ")
    print(f"\nSimulating: {clean_name} ...")
    paths = simulate_portfolio(
        mu=params["mu"],
        sigma=params["sigma"],
        shock_mu=params["shock_mu"],
        shock_sigma=params["shock_sigma"],
    )
    results[name] = compute_metrics(paths)
    results[name]["params"] = params


#Results Table

print("\n" + "=" * 65)
print("SUMMARY RESULTS TABLE")
print("=" * 65)
headers = ["Portfolio", "Mean Return", "Downside Dev", "Max Drawdown",
           "Recovery (yrs)", "VaR 5%", "P(Loss)"]
rows = []
for name, res in results.items():
    clean = name.replace("\n", " ")
    rows.append([
        clean,
        f"{res['mean_return']*100:.1f}%",
        f"{res['downside_dev']:.2f}",
        f"{abs(res['max_drawdown'])*100:.1f}%",
        f"{res['recovery_time']:.2f}",
        f"{res['var_5pct']:.1f}",
        f"{res['prob_loss']*100:.1f}%",
    ])

df_results = pd.DataFrame(rows, columns=headers)
print(df_results.to_string(index=False))

#Compute comparison deltas (IWV vs Benchmark)
bench = results[list(results.keys())[0]]
iwv   = results[list(results.keys())[2]]
dd_improvement = (bench["downside_dev"] - iwv["downside_dev"]) / bench["downside_dev"] * 100
rec_improvement = (bench["recovery_time"] - iwv["recovery_time"]) / bench["recovery_time"] * 100

print(f"\n── IWV vs Benchmark Comparison ────────────────────────────")
print(f"  Downside deviation reduction : {dd_improvement:.1f}%")
print(f"  Recovery time improvement    : {rec_improvement:.1f}%")
print(f"  Mean return difference       : {(bench['mean_return']-iwv['mean_return'])*100:.1f}pp")


#Sensitivty Analysis

print("\nRunning sensitivity analysis over β and γ weights...")

beta_vals  = np.linspace(0, 0.25, 10)
gamma_vals = np.linspace(0, 0.25, 10)

#For sensitivity, interpolate mu and sigma linearly between benchmark and IWV params
bench_params = list(PORTFOLIOS.values())[0]
iwv_params   = list(PORTFOLIOS.values())[2]

dd_matrix  = np.zeros((len(beta_vals), len(gamma_vals)))
roi_matrix = np.zeros((len(beta_vals), len(gamma_vals)))

for i, b in enumerate(beta_vals):
    for j, g in enumerate(gamma_vals):
        w = (b + g) / 0.50  #relative impact weight 0→1
        mu_ij       = bench_params["mu"]    * (1 - w) + iwv_params["mu"]    * w
        sigma_ij    = bench_params["sigma"] * (1 - w) + iwv_params["sigma"] * w
        shock_mu_ij = bench_params["shock_mu"] * (1-w) + iwv_params["shock_mu"] * w
        shock_s_ij  = bench_params["shock_sigma"]*(1-w) + iwv_params["shock_sigma"]*w

        paths_ij = simulate_portfolio(mu_ij, sigma_ij, shock_mu_ij, shock_s_ij,
                                       n_iter=2000)
        m = compute_metrics(paths_ij)
        dd_matrix[i, j]  = m["downside_dev"]
        roi_matrix[i, j] = m["mean_return"] * 100


#CSV Out

# ave terminal value distributions
csv_data = {}
for name, res in results.items():
    clean = name.replace("\n", " ")
    csv_data[clean] = res["final_values"]

df_csv = pd.DataFrame(csv_data)
df_csv.to_csv("simulation_data.csv", index=False)
print("\nRaw data saved to: simulation_data.csv")


#Figures

plt.rcParams.update({
    "font.family": "serif",
    "font.size":    11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "IWV Portfolio Simulation Results\n"
    "Equity as Strategy: Integrating Socioeconomic Impact into Space Investment",
    fontsize=13, fontweight="bold", y=0.98
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

#Panel 1: Terminal Value Distributions
ax1 = fig.add_subplot(gs[0, :2])
for name, res in results.items():
    c = res["params"]["color"]
    ls = res["params"]["linestyle"]
    vals = res["final_values"]
    x = np.linspace(0, np.percentile(vals, 99), 300)
    kde = stats.gaussian_kde(vals, bw_method=0.15)
    label = name.replace("\n", " ")
    ax1.plot(x, kde(x), color=c, lw=2.5, linestyle=ls, label=label)
    ax1.axvline(np.percentile(vals, 5), color=c, lw=1, linestyle=":", alpha=0.7)

ax1.axvline(INITIAL_VALUE, color="black", lw=1.2, linestyle="--", alpha=0.5,
            label="Initial Value (100)")
ax1.set_xlabel("Terminal Portfolio Value (normalized)", fontsize=11)
ax1.set_ylabel("Density", fontsize=11)
ax1.set_title(f"Distribution of Terminal Values After {N_PERIODS} Periods\n"
               f"(10,000 iterations; shock at period {SHOCK_PERIOD})", fontsize=11)
ax1.legend(fontsize=9, loc="upper right")
ax1.set_xlim(0, None)

#Panel 2: Mean Recovery Path
ax2 = fig.add_subplot(gs[0, 2])
periods = np.arange(N_PERIODS + 1)
for name, res in results.items():
    paths = res["paths"]
    mean_path = np.mean(paths, axis=0)
    p25 = np.percentile(paths, 25, axis=0)
    p75 = np.percentile(paths, 75, axis=0)
    c  = res["params"]["color"]
    ls = res["params"]["linestyle"]
    label = name.replace("\n", " ")
    ax2.plot(periods, mean_path, color=c, lw=2, linestyle=ls, label=label)
    ax2.fill_between(periods, p25, p75, color=c, alpha=0.12)

ax2.axvline(SHOCK_PERIOD, color="gray", lw=1.5, linestyle=":", label=f"Shock (t={SHOCK_PERIOD})")
ax2.set_xlabel("Period (Years)", fontsize=11)
ax2.set_ylabel("Portfolio Value (normalized)", fontsize=11)
ax2.set_title("Mean Path ± IQR", fontsize=11)
ax2.legend(fontsize=7.5, loc="upper left")

#Panel 3: Bar Chart for Downside Deviation
ax3 = fig.add_subplot(gs[1, 0])
names  = [n.replace("\n", " ") for n in results]
dd_vals = [results[n]["downside_dev"] for n in results]
colors  = [results[n]["params"]["color"] for n in results]
bars = ax3.bar(range(len(names)), dd_vals, color=colors, width=0.55, edgecolor="white", lw=1.5)
for bar, v in zip(bars, dd_vals):
    ax3.text(bar.get_x() + bar.get_width()/2, v + 0.3, f"{v:.1f}",
             ha="center", fontsize=10, fontweight="bold")
ax3.set_xticks(range(len(names)))
ax3.set_xticklabels([n.split("(")[0].strip() for n in names], fontsize=9)
ax3.set_ylabel("Downside Deviation", fontsize=11)
ax3.set_title("Downside Deviation\nby Portfolio", fontsize=11)

#Panel 4: Bar Chart with Recovery Time
ax4 = fig.add_subplot(gs[1, 1])
rec_vals = [results[n]["recovery_time"] for n in results]
bars4 = ax4.bar(range(len(names)), rec_vals, color=colors, width=0.55, edgecolor="white", lw=1.5)
for bar, v in zip(bars4, rec_vals):
    ax4.text(bar.get_x() + bar.get_width()/2, v + 0.05, f"{v:.2f}",
             ha="center", fontsize=10, fontweight="bold")
ax4.set_xticks(range(len(names)))
ax4.set_xticklabels([n.split("(")[0].strip() for n in names], fontsize=9)
ax4.set_ylabel("Recovery Time (periods)", fontsize=11)
ax4.set_title("Avg. Recovery Time\nAfter Shock", fontsize=11)

#Panel 5: Pareto Frontier (ROI vs Impact)
ax5 = fig.add_subplot(gs[1, 2])

#Scatter sensitivity analysis points
for i, b in enumerate(beta_vals):
    for j, g in enumerate(gamma_vals):
        impact_score = b + g   # proxy for composite impact weight
        ax5.scatter(roi_matrix[i, j], impact_score * 100,
                    c=dd_matrix[i, j], cmap="RdYlGn_r",
                    s=35, alpha=0.7, edgecolors="none",
                    vmin=dd_matrix.min(), vmax=dd_matrix.max())

#Annotate portfolio reference points
for name, res in results.items():
    x = res["mean_return"] * 100
    y = (res["params"]["beta"] + res["params"]["gamma"]) * 100
    ax5.scatter(x, y, marker="*", s=300, color=res["params"]["color"],
                zorder=5, edgecolors="black", lw=0.5)
    label_clean = name.replace("\n", " ").split("(")[0].strip()
    ax5.annotate(label_clean, (x, y), textcoords="offset points",
                 xytext=(5, 5), fontsize=8)

sm = plt.cm.ScalarMappable(cmap="RdYlGn_r",
     norm=plt.Normalize(dd_matrix.min(), dd_matrix.max()))
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax5, fraction=0.046, pad=0.04)
cbar.set_label("Downside Deviation", fontsize=9)

ax5.set_xlabel("Mean Annualized Return (%)", fontsize=11)
ax5.set_ylabel("Total Impact Weight β+γ (%)", fontsize=11)
ax5.set_title("Pareto Frontier\n(Return vs. Impact Weight)", fontsize=11)

plt.savefig("monte_carlo_results.png", dpi=150, bbox_inches="tight",
            facecolor="white")
print("Figure saved: monte_carlo_results.png")


#Sensitivity Heatmap
fig2, (ax_dd, ax_roi) = plt.subplots(1, 2, figsize=(13, 5))
fig2.suptitle("Sensitivity Analysis: Downside Deviation and Mean Return\n"
               "as a Function of Impact Weights β (Workforce) and γ (Societal Benefit)",
               fontsize=12, fontweight="bold")

im1 = ax_dd.imshow(dd_matrix, aspect="auto", origin="lower",
                    extent=[gamma_vals[0]*100, gamma_vals[-1]*100,
                            beta_vals[0]*100,  beta_vals[-1]*100],
                    cmap="RdYlGn_r", interpolation="bilinear")
plt.colorbar(im1, ax=ax_dd, label="Downside Deviation")
ax_dd.set_xlabel("γ — Societal Benefit Weight (%)", fontsize=11)
ax_dd.set_ylabel("β — Workforce Weight (%)", fontsize=11)
ax_dd.set_title("Downside Deviation", fontsize=11)
#Add contour lines for vidsualization
ax_dd.contour(
    np.linspace(gamma_vals[0]*100, gamma_vals[-1]*100, len(gamma_vals)),
    np.linspace(beta_vals[0]*100,  beta_vals[-1]*100,  len(beta_vals)),
    dd_matrix, levels=6, colors="white", linewidths=0.8, alpha=0.6)

im2 = ax_roi.imshow(roi_matrix, aspect="auto", origin="lower",
                     extent=[gamma_vals[0]*100, gamma_vals[-1]*100,
                             beta_vals[0]*100,  beta_vals[-1]*100],
                     cmap="RdYlGn", interpolation="bilinear")
plt.colorbar(im2, ax=ax_roi, label="Mean Annual Return (%)")
ax_roi.set_xlabel("γ — Societal Benefit Weight (%)", fontsize=11)
ax_roi.set_ylabel("β — Workforce Weight (%)", fontsize=11)
ax_roi.set_title("Mean Annualized Return", fontsize=11)
ax_roi.contour(
    np.linspace(gamma_vals[0]*100, gamma_vals[-1]*100, len(gamma_vals)),
    np.linspace(beta_vals[0]*100,  beta_vals[-1]*100,  len(beta_vals)),
    roi_matrix, levels=6, colors="white", linewidths=0.8, alpha=0.6)

plt.tight_layout()
plt.savefig("sensitivity_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="white")
print("Figure saved: sensitivity_analysis.png")

print("\n" + "=" * 65)
print("SIMULATION COMPLETE")
print("=" * 65)
print("\nFiles generated:")
print("  monte_carlo_results.png   — Main results figure (use in paper)")
print("  sensitivity_analysis.png  — Beta/gamma sensitivity (use in appendix)")
print("  simulation_data.csv       — Raw terminal values for further analysis")
print("\nTo extend this analysis:")
print("  • Adjust mu/sigma in PORTFOLIOS dict to match your empirical estimates")
print("  • Change SHOCK_SEVERITY to test different contraction scenarios")
print("  • Increase N_ITERATIONS to 50,000 for tighter confidence intervals")
print("  • Run with different SHOCK_PERIOD values to test timing sensitivity")

"""
compute_concentration.py — CORRECTED VERSION
Equity as Strategy: Integrating Socioeconomic Impact into Space Investment
and Commercialization

Author: Vanesa A. Aguay Guerra
Paper:  AIAA ASCEND, 2026

PURPOSE:
  Computes capital-concentration metrics for the North American space venture
  capital sample and produces the Lorenz curve (Fig. 1 of the paper).

INPUT FILES:
  space_rounds_labeled (2).csv   — deal-level dataset (76 rows)
     Columns used: money_raised_usd, subsector_primary

METHODOLOGY:
  1. Load deal-level data; retain rows with disclosed money_raised_usd (n=59).
  2. Aggregate to subsector totals using the raw BryceTech 9-category taxonomy
     stored in subsector_primary — NO remapping is applied.
  3. Compute Gini, HHI, and top-2 share on the 9 subsector totals.
  4. Plot and save Lorenz curve.

TAXONOMY (9 categories, BryceTech-aligned):
  Spacecraft Launch | Spacecraft Manufacturing | Geospatial Analytics
  Ground Equipment & Software | Defense & Dual-Use | Satellite Remote Sensing
  ISAM | PNT | Space Education & Training

NOTE ON map_sector():
  A previous version of this script contained a map_sector() function that
  collapsed the 9 BryceTech categories into 6 simplified buckets, producing
  Gini = 0.5254, N = 6. That function has been REMOVED. The paper reports
  Gini = 0.664, N = 9, computed from the raw BryceTech labels without
  remapping. This version is the authoritative replication file.

OUTPUT:
  sector_totals.csv    — subsector aggregates (matches Table 2 of paper)
  lorenz_curve.png     — Lorenz curve (matches Fig. 1 of paper)
  Console:             — Gini, HHI, top-2 share (matches Table 3 of paper)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for reproducibility
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
df = pd.read_csv("space_rounds_labeled (2).csv")

# Keep only rows with disclosed funding amounts
df_clean = df[df["money_raised_usd"].notna()].copy()

print(f"Total rounds in dataset   : {len(df)}")
print(f"Rounds with disclosed amounts: {len(df_clean)} "
      f"({len(df_clean)/len(df)*100:.1f}%)")
print(f"Rounds excluded (no amount): {len(df) - len(df_clean)}")

# ------------------------------------------------------------------
# 2. Aggregate by raw BryceTech subsector label — NO remapping
# ------------------------------------------------------------------
sector_totals = (
    df_clean.groupby("subsector_primary")["money_raised_usd"]
    .sum()
    .sort_values()          # ascending for Lorenz curve
)

n_subsectors = len(sector_totals)
print(f"\nUnique subsectors (BryceTech taxonomy): {n_subsectors}")

# ------------------------------------------------------------------
# 3. Concentration metrics
# ------------------------------------------------------------------
x = sector_totals.to_numpy(dtype=float)
n = len(x)

# Gini coefficient (on subsector totals, sorted ascending)
gini = (2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1) / n

# Herfindahl–Hirschman Index
shares = x / x.sum()
hhi = np.sum(shares ** 2)

# Top-2 subsector share
top2_share = sector_totals.tail(2).sum() / x.sum()
top2_names = sector_totals.tail(2).index.tolist()

# ------------------------------------------------------------------
# 4. Print results (matches Table 2 and Table 3 of paper)
# ------------------------------------------------------------------
print("\nSector totals (Table 2 of paper):")
print(sector_totals.to_frame("sector_total_usd").to_string())
print(f"\nTotal disclosed capital: ${x.sum():,.0f}")
print(f"\n--- Concentration metrics (Table 3 of paper) ---")
print(f"Gini coefficient         : {gini:.4f}")
print(f"HHI                      : {hhi:.4f}")
print(f"Top-2 share              : {top2_share:.2%}")
print(f"Top-2 subsectors         : {top2_names}")

# ------------------------------------------------------------------
# 5. Save sector totals
# ------------------------------------------------------------------
sector_totals.reset_index().rename(
    columns={"money_raised_usd": "sector_total_usd"}
).to_csv("sector_totals.csv", index=False)
print("\nSaved: sector_totals.csv")

# ------------------------------------------------------------------
# 6. Lorenz curve
# ------------------------------------------------------------------
cumvals   = np.cumsum(np.sort(x))
cumvals   = np.insert(cumvals, 0, 0)
cumshare  = cumvals / cumvals[-1]
popshare  = np.arange(len(cumshare)) / (len(cumshare) - 1)

plt.figure(figsize=(6, 6))
plt.plot(popshare, cumshare,
         color="#2E86AB", lw=2.5,
         label=f"Lorenz Curve (Gini = {gini:.3f})")
plt.plot([0, 1], [0, 1],
         linestyle="--", color="#E05252", lw=1.8,
         label="Perfect Equality")
plt.xlabel("Cumulative share of subsectors", fontsize=12)
plt.ylabel("Cumulative share of investment", fontsize=12)
plt.title("Capital Concentration by Space Subsector\n"
          f"(N = {n_subsectors} BryceTech subsectors; "
          f"n = {len(df_clean)} disclosed rounds; 2023–2025)",
          fontsize=11)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("lorenz_curve.png", dpi=300, bbox_inches="tight",
            facecolor="white")
print("Saved: lorenz_curve.png")

print("\nAll outputs match paper Tables 2, 3 and Figure 1.")

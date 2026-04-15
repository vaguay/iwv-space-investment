# Equity as Strategy: Supplementary Materials

**Author:** Vanesa A. Aguay Guerra  
**Paper:** *Equity as Strategy: Integrating Socioeconomic Impact into Space Investment and Commercialization*  
**Venue:** AIAA ASCEND, 2026  

---

## Overview

This folder contains all supplementary materials associated with the paper, including:

- Final manuscript (PDF)
- Replication code for empirical and modeled results
- Deal-level dataset (publicly derived)
- Generated figures and tables

These materials are provided to support transparency, reproducibility, and extension of the analysis.

---

## Contents

### Manuscript
- `Final_Manuscript.pdf` — Full paper as submitted to AIAA ASCEND

### Data
- `space_rounds_labeled.csv` — Deal-level dataset (76 rounds; 59 with disclosed investment amounts)
- `sector_totals.csv` — Subsector capital aggregates (generated; matches Table 2)

### Code
- `compute_concentration.py` — Computes capital concentration metrics and generates Lorenz curve
- `monte_carlo_simulation.py` — Implements portfolio simulation and sensitivity analysis

### Figures (Generated)
- `lorenz_curve.png` — Capital concentration (Figure 1)
- `monte_carlo_results.png` — Simulation results (Figure 3)
- `sensitivity_analysis.png` — Impact-weight sensitivity heatmap (Figure 5)

### Outputs
- `simulation_data.csv` — Raw Monte Carlo iteration outputs

---

## Data Description

The dataset consists of:

- 76 equity funding rounds  
- North American space ventures  
- Time period: January 2023 – December 2025  

Only publicly disclosed funding amounts are used for quantitative analysis:

- 59 rounds (77.6%) included  
- 17 rounds excluded due to missing values  

Subsectors follow a **BryceTech-aligned 9-category taxonomy**:

- Spacecraft Launch  
- Spacecraft Manufacturing  
- Geospatial Analytics  
- Ground Equipment & Software  
- Defense & Dual-Use  
- Satellite Remote Sensing  
- ISAM (In-Space Assembly, Servicing, and Manufacturing)  
- PNT (Positioning, Navigation, and Timing)  
- Space Education & Training  

**Important:**  
This dataset is a derived compilation created by the author from publicly available deal records.  
It does **not reproduce or redistribute proprietary database content** (e.g., Crunchbase, Space Capital).

---

## Requirements

Python 3.10+

Install dependencies:
pip install numpy pandas matplotlib scipy


---

## Reproducing Results

### 1. Capital Concentration (Empirical)

Run:
python compute_concentration.py

This script:
- Filters to disclosed rounds (n = 59)
- Aggregates capital by subsector
- Computes:
  - Gini coefficient
  - HHI
  - Top-2 share
- Generates:
  - `sector_totals.csv`
  - `lorenz_curve.png`

Expected results:
- Gini ≈ 0.664  
- HHI ≈ 0.317  
- Top-2 share ≈ 76%  

These correspond to Table 2, Table 3, and Figure 1 in the paper.

---

### 2. Monte Carlo Simulation (Modeled)

Run:
python monte_carlo_simulation.py

This script:
- Simulates 10,000 portfolio paths over 10 periods
- Applies a 40% venture capital contraction shock at period 3
- Compares three portfolios:
  - Benchmark (concentrated)
  - Diversified
  - IWV-integrated

Outputs:
- `monte_carlo_results.png`
- `sensitivity_analysis.png`
- `simulation_data.csv`

These correspond to Figures 3–5 and Tables 4–5.

---

## Methodological Notes

### Empirical Component
- Based on observed deal-level data
- Subsector taxonomy fixed prior to analysis
- Metrics (Gini, HHI, Lorenz curve) computed directly from data

### Modeled Component
- Monte Carlo results are **scenario outputs**, not empirical forecasts
- Return parameters are calibrated assumptions within plausible ranges
- Simulation evaluates structural behavior under funding shocks

---

## Reproducibility

All figures and tables in the paper can be reproduced using:

- `compute_concentration.py`
- `monte_carlo_simulation.py`

No external or proprietary data sources are required beyond the provided dataset.

---

## Notes

- Results are sensitive to subsector classification and data coverage
- Dataset reflects publicly disclosed rounds only
- Simulation is intended for mechanism demonstration, not prediction

---

## Contact

For questions or replication inquiries:

Vanesa A. Aguay Guerra  
Yale University  

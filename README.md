# Airspace Risk Twin — Slice A: Reproducing the TrajAirNet Baseline

Short-horizon aircraft trajectory prediction in non-towered terminal airspace, as the first slice of a larger conflict-risk system.

This slice does one thing and does it honestly: **reproduce a published baseline before building anything new.** If a known result won't reproduce, that's a cheap thing to discover now rather than months into a custom model.

## Why this problem

Around a non-towered airport there is no controller sequencing traffic — pilots predict each other's paths from experience. Predicting those paths automatically, with a usable sense of *how uncertain each prediction is*, is the foundation for detecting conflicts between aircraft. This repo is step one: a reproducible trajectory-prediction baseline on real ADS-B data.

## Data

**TrajAir** (`7days1` subset) — real ADS-B aircraft trajectories recorded at Pittsburgh-Butler Regional Airport (KBTP), a single-runway non-towered general-aviation airport.

- Source: https://theairlab.org/trajair/
- Paper: Patrikar et al., *Predicting Like A Pilot* (ICRA 2022), arXiv:2109.15158
- **License: CC BY 4.0 — commercial use permitted with attribution.** This repo uses the dataset under those terms and attributes it here.
- Positions are in kilometres in an airport-centred local frame. Evaluation follows the paper: 11 s observation, 120 s prediction horizon.

## What's here

| File | Purpose |
|------|---------|
| `TrajAirNet_SliceA.ipynb` | Colab notebook: environment, data, train, test — end to end |
| `constant_velocity.py` | Constant-velocity baseline (the floor model), numpy-only |
| `DECISIONS.md` | Engineering choices and why |
| `results/` | Recorded ADE/FDE runs |

## Setup

Runs on Google Colab (free T4 GPU is enough for the `7days1` subset). The notebook deliberately does **not** use the upstream 2022 `requirements.txt` — see `DECISIONS.md`. Open the notebook, set the runtime to T4 GPU, run top to bottom.

## Metrics

- **ADE** — Average Displacement Error: mean distance between predicted and true positions across all predicted timesteps.
- **FDE** — Final Displacement Error: distance at the final predicted point.

Lower is better; both in kilometres.

## Results

Official numbers from the TrajAirNet paper (Table I; ADE/FDE in km, 11 s obs / 120 s pred). These are the reference to reproduce against:

| Method | 7Days-1 | 7Days-2 | 7Days-3 | 7Days-4 |
|--------|---------|---------|---------|---------|
| Constant Velocity (paper) | 1.79 / 4.08 | 1.90 / 4.31 | 1.92 / 4.30 | 1.82 / 4.16 |
| TrajAirNet (paper) | 0.73 / 1.42 | 0.81 / 1.63 | 0.86 / 1.72 | 0.71 / 1.41 |

My reproduction on `7days1`:

| Method | ADE (mine) | FDE (mine) | Paper ADE/FDE | Epochs | Notes |
|--------|-----------|-----------|---------------|--------|-------|
| TrajAirNet | _TODO_ | _TODO_ | 0.73 / 1.42 | _TODO_ | |
| Constant Velocity | _TODO_ | _TODO_ | 1.79 / 4.08 | — | my `constant_velocity.py` |

Exact match is not expected — TrajAirNet samples K=5 trajectories, so seed and sampling differences move the numbers. Landing in the same neighbourhood as the paper counts as a successful reproduction.

> **Note on the constant-velocity floor:** the paper's constant-velocity figure (~1.79 ADE) uses their exact evaluation protocol over the full 120 s horizon. `constant_velocity.py` here uses a simpler direct scheme, so its number may differ — the point is to have a no-learning floor that any real model must beat, and to state the protocol next to the number. Don't expect it to match the paper's CV row exactly.

## Attribution

TrajAir dataset © the authors, released under CC BY 4.0:

> J. Patrikar, B. Moon, J. Oh, and S. Scherer, "Predicting Like A Pilot: Dataset and Method to Predict Socially-Aware Aircraft Trajectories in Non-Towered Terminal Airspace," ICRA 2022.

TrajAirNet code: https://github.com/castacks/trajairnet

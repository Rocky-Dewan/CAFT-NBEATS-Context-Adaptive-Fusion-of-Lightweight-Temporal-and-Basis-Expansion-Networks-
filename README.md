# CAFT-NBEATS

**Context-Adaptive Fusion of Lightweight Temporal and Basis-Expansion Networks for multi-horizon PV / active-power forecasting.**

One compact model forecasts **30 min, 2 h, 6 h, 12 h and 24 h** ahead in a single forward pass, using 24 hours (288 × 5-minute steps) of history from the DKASC Alice Springs dataset.

> **Status: research prototype.** Data-integrity gates (units, meter identity, sign convention, timestamp contract) are not source-verified, so reported numbers are **exploratory** and must not be quoted as final benchmarks. See [Limitations](#limitations).

---

## Highlights

- **Dual-branch architecture**: a causal gated TCN (recent dynamics, ramps) + an N-BEATS-inspired basis-expansion branch (daily / seasonal / solar-geometry structure).
- **Horizon-conditioned adaptive gate** fuses the two branches; optional zero-initialised residual correction and recent-regime gate context (ramp / irradiance variability).
- **Shared multi-horizon head**: all five horizons from one model, trained with a masked, horizon-weighted Huber loss.
- **Leakage-safe protocol**: chronological splits, training-only scalers/imputation, no target interpolation, calibration period disjoint from model selection, untouched final-test year.
- **Research-integrity preflight**: strict gate for units, target identity, negative-value semantics and off-grid timestamps.
- **Evaluation toolkit**: 10-seed runs, baselines, ablations, paired day-block bootstrap + Holm correction, day/night/twilight/ramp/season regimes, calibrated prediction intervals, grouped permutation importance, Integrated-Gradients XAI, efficiency and latency measurements.

---

## Architecture

```
24 h history  [288 × 25 features]
        │
  Shared encoder  Linear → LayerNorm → GELU → Dropout   (d = 32)
        │
   ┌────┴─────────────────────┐
   │                          │
 TCN branch                Basis branch
 4 × causal gated conv     window summaries (last, 1 h, 3 h, 24 h)
 (dilations 1,2,4,8)       → basis coefficients × future solar/calendar basis
   │                          │
   └──────► Adaptive gate ◄───┘   (+ future-known features, horizon embedding, regime context)
                 │
   pred = g·TCN + (1−g)·Basis (+ 0.1·residual)
                 │
        5 outputs: 30 min | 2 h | 6 h | 12 h | 24 h
```

| Component | Role |
|---|---|
| Shared temporal encoder | Compact latent representation reused by both branches |
| Causal gated TCN (dilations 1/2/4/8) | Short-term dynamics, ramps |
| Basis-expansion branch | Trend, daily/annual cycle, solar geometry; interpretable coefficients |
| Horizon embedding (5 × 8) | Lets one shared model behave differently per horizon |
| Adaptive gate (sigmoid) | Horizon- and context-dependent branch weighting |
| Residual fusion head | Small learned correction, zero-initialised |
| Masked Huber loss + auxiliary branch losses | Robust joint training; keeps both branches informative |

---

## Data

- **Source:** [DKA Solar Centre – Alice Springs](https://dkasolarcentre.com.au/download?location=alice-springs) annual CSV files (not redistributed here).
- **Target column used:** `96DKAMasterMeter1ActivePower` (5-minute).
- **Weather inputs:** GHI, DHI, temperature, relative humidity (wind is excluded when coverage is insufficient).
- Place yearly files as `AliceSprings<YEAR>.csv` in a folder listed in `DATAROOTS`, or set `YEARFILES[year]` explicitly.

### Split protocol

| Period | Use |
|---|---|
| Training years (configurable, e.g. 2020–2023 or 2015–2023) | Fit weights, scalers, medians |
| Jan–Sep 2024 | Hyperparameter selection, early stopping |
| Oct–Dec 2024 | Residual interval calibration only |
| 2025 | Locked final test |
| 2026 | Excluded |

---

## Preprocessing

Schema detection · timestamp parsing (local site time) · duplicate audit · 5-minute resampling and full-grid reindexing · off-grid timestamp exclusion · physical range screening of weather · causal forward-fill (≤ 1 h) · training-median imputation · target masking (never interpolated) · negative-value policy · solar-position and sine/cosine calendar features · ramp / rolling-variability features · training-only standardisation · 288-step sliding windows with five future targets.

---

## Quick start

```bash
git clone https://github.com/Rocky-Dewan/caft-nbeats.git
cd caft-nbeats
pip install numpy pandas scipy scikit-learn matplotlib torch lightgbm jupyter
```

1. Put the annual DKASC CSVs in a data folder and add it to `DATAROOTS` in the config cell.
2. Open the notebook and run top to bottom with a profile:

```bash
PVPROFILE=quick    jupyter nbconvert --to notebook --execute CAFT_NBEATS.ipynb   # smoke test
PVPROFILE=standard jupyter nbconvert --to notebook --execute CAFT_NBEATS.ipynb   # 5 seeds
PVPROFILE=full     jupyter nbconvert --to notebook --execute CAFT_NBEATS.ipynb   # 10 seeds, HPO, ablations
```

| Profile | Seeds | Max epochs | Use |
|---|---|---|---|
| `quick` | 1 | 6 | Pipeline / schema check |
| `standard` | 5 | 35 | Development |
| `full` | 10 | 60 | Final multi-seed evidence |

### Key configuration switches

| Variable | Meaning |
|---|---|
| `STRICTRESEARCHPREFLIGHT` | `True` blocks training until all data gates are verified |
| `POWERUNITSVERIFIED`, `POWERDIVISORTOKW`, `POWERUNITEVIDENCE` | Unit verification and conversion |
| `TARGETSENSOREQUIVALENCECONFIRMED` + evidence | Same physical meter across years |
| `TARGETSEMANTICS`, `NEGATIVEPOWERPOLICY` | `pvgeneration` vs `signednetpower`; `keepsigned` / `clipsmallnoise` / `masknegative` |
| `RATEDCAPACITYKW` | Verified capacity for capacity-normalised nRMSE |
| `RUNROLLINGORIGIN` | Optional expanding-window re-fit experiment |

---

## Outputs

Each run writes a time-stamped directory with `tables/`, `figures/`, `models/`, `logs/`, `forecasts/`: preflight reports, split audits, per-horizon metrics (mean ± SD over seeds), paired tests, regime metrics, ablations, interval coverage, gate/branch summaries, XAI tables, cost table, saved model + preprocessing parameters, 2025 forecasts, and a SHA-256 manifest.

---

## Current exploratory findings

Observed in the latest saved run:

- **Daylight accuracy is strong at short lead times.** Daylight test RMSE ≈ 18.2 with R² ≈ 0.90 at 30 min, rising to RMSE ≈ 28.3 and R² ≈ 0.76 at 24 h.
- **All-sample RMSE ≈ 396 and R² ≈ 0.02 are dominated by night-time samples** (night RMSE ≈ 559), versus validation RMSE ≈ 12–20. This large validation→test gap points to a 2025 target-data issue that must be audited before any claim.
- **Rapid-ramp periods are the weak point** (RMSE ≈ 44, R² ≈ 0 at all horizons): longer-lead forecasts track the daily envelope but smooth cloud-driven fluctuations.
- **No statistically established advantage over the validation-selected comparator** (paired day-block bootstrap, Holm-adjusted p = 1.0 at every horizon).
- **Ablations:** the full model does not beat the basis-only variant in the latest run, so the adaptive-fusion contribution is **unproven**.
- **Calibrated 80 % intervals** reach ≈ 88–90 % empirical 2025 coverage (conservative).

---

## Limitations

- Exact unit, sign convention and physical meter of `96DKAMasterMeter1ActivePower` are not source-verified; 
- Future inputs are deterministic calendar/solar features only — no weather forecasts — which limits long-horizon prediction of cloud events.
- Single site; no external-site validation yet.
- Rolling-origin evaluation is optional and disabled by default.
- Feature attributions are model-behaviour diagnostics, not causal effects.

## Roadmap

- [ ] Verify units / meter semantics from DKASC metadata and pass strict preflight
- [ ] Audit 2025 night-time outliers behind the high all-sample RMSE
- [ ] Add NWP / satellite irradiance forecasts as future covariates
- [ ] Enable rolling-origin and second-site validation
- [ ] Test whether adaptive fusion helps in ramp / cloudy regimes

---

## Citation

```bibtex
@misc{caftnbeats,
  title  = {CAFT-NBEATS: Context-Adaptive Fusion of Lightweight Temporal and Basis-Expansion Networks for Multi-Horizon PV Forecasting},
  author = {Md Rocky Dewan},
  year   = {2026},
  note   = {Research prototype}
}
```

## License
DKASC data are subject to the DKA Solar Centre terms of use.

## Acknowledgements

Data: DKA Solar Centre, Alice Springs. Architecture inspired by TCNs and N-BEATS.

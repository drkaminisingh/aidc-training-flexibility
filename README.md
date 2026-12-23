# Grid-responsive scheduling of AI training workloads in data centers

Code for the paper *Grid-Responsive Scheduling of AI Training Workloads in Data Centers from Meter-Level Load
Decomposition* (K. Singh, R. K. Ahir, A. Marinoni), submitted to IEEE Transactions on Smart Grid.

The method estimates the shiftable AI-training load of a data center from facility-meter and GPU-utilization data,
and schedules it against a time-varying electricity price with a linear program (LP). The LP conserves training
energy, respects the IT capacity, and never raises the facility peak.

## Data

The study uses the MIT Supercloud dataset [Samsi et al., IEEE HPEC 2021, doi:10.1109/HPEC49654.2021.9622850].
Its licence (CC BY-NC-ND 4.0) does not allow derived data to be redistributed, so **this repository contains no
data from it**. `preprocessing/download_supercloud.md` explains how to obtain the data, and
`preprocessing/build_inputs.py` rebuilds every model input from it.

`inputs/price_profile.csv` is the synthetic day-ahead-style price used in the paper (288 five-minute values,
$/kWh). It is the authors' own data.

## Requirements

- Python 3.9 or later: `pip install -r requirements.txt`
- GAMS 54.1.0 with CPLEX and GDXXRW (Windows, for the Excel links).

## Run order

| Step | Command | Output |
|---|---|---|
| 1 | Prepare a 5-min table with columns `timestamp, utilization_gpu_pct, total_load_w` (see `preprocessing/download_supercloud.md`) | `five_min.csv` |
| 2 | `python preprocessing/build_inputs.py five_min.csv` | `data/decomposition_5min.csv`, `gams/Data*.xlsx` |
| 3 | Run `gams/AIDC_load_shift_MC.gms` in the `gams/` folder, then copy `sensitivity.xlsx`, `montecarlo.xlsx` and `fflex.xlsx` to `results/` | GAMS result workbooks |
| 4 | `python analysis/threshold_benchmark_analysis.py` | `results/threshold_sensitivity.csv`, `results/benchmarks.csv` |
| 5 | `python figures/make_figures.py` | `figures/out/Fig3`–`Fig9` |

Model parts in the GAMS file:
- **A:** representative day, 10 April 2021.
- **B:** training load scaled by −50% to +50%.
- **C:** Monte Carlo, 1,000 trials over the 52 days with ±5% price deviations.
- **D:** shiftable fraction f_flex = 0.1–1.0 over the 52 days.

For Fig. 4, export the `report` parameter of `load.gdx` to `results/load_export_Dec11.xlsx` (sheet `report`). It is
not stored here because it holds 5-min values derived from the dataset.

## Results to check against

| Quantity | Value |
|---|---|
| Part A, 10 April 2021, f_flex = 0.3: daily cost without shifting / saving | $1,905.64 / $35.92 (1.88%) |
| Part A: shifted energy, facility peak | 425.5 kWh, 881.3 kW (unchanged) |
| Part C: mean daily saving (P5–P95) | $49.85 ($4.62–$117.09) |
| Part C: projected annual saving | $18.2k |
| Part D: mean daily saving at f_flex = 0.1 / 0.3 / 1.0 | $16.46 / $49.07 / $159.40 |
| Threshold 55% / 65% / 75%: mean daily saving | $55.07 / $49.07 / $33.10 |
| Benchmarks: no peak limit / cheapest 6-h window | $49.47 (peak raised on 14 days) / $48.81 |

`results/` holds the aggregate result tables reported in the paper (daily and per-trial values, no 5-min data).

## Layout

```
gams/            LP model (Parts A-D); build_inputs.py writes its input workbooks here
preprocessing/   rebuilds the inputs from the public dataset
analysis/        GPU-threshold sensitivity and benchmarks (merit-order form of the same LP)
figures/         figure script
inputs/          price profile
results/         aggregate results used in the paper
```

## Citation

See `CITATION.cff`. Please also cite the MIT Supercloud dataset.

## Licence

Code: MIT (see `LICENSE`). The MIT Supercloud data remain under their own licence.

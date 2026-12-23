"""GPU-threshold sensitivity, benchmarks and 52-day overview for the AIDC load-shifting paper (V5).

Re-implements the LP of Eq. (15) as its merit-order solution (Section III-C, Algorithm 1). At a 65% threshold it
reproduces the GAMS Part D results exactly (mean saving $49.07/day, 10 April $35.92, 19 days with a lower peak).

Usage: python analysis/threshold_benchmark_analysis.py
  reads data/decomposition_5min.csv (made by preprocessing/build_inputs.py) and inputs/price_profile.csv
  writes results/threshold_sensitivity.csv and results/benchmarks.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

DT, ALPHA, PIDLE, BETA, PUE = 5 / 60, 0.2, 18.6083799, 0.34, 1.2

ROOT = Path(__file__).resolve().parents[1]

def load(table=ROOT / "data" / "decomposition_5min.csv", price_csv=ROOT / "inputs" / "price_profile.csv"):
    raw = pd.read_csv(table, usecols=["timestamp", "utilization_gpu_pct", "total_load_w"])
    raw["day"] = pd.to_datetime(raw.timestamp).dt.date
    days = sorted(raw.day.unique())
    pit = np.stack([raw[raw.day == d].total_load_w.values / PUE / 1000 for d in days])   # IT load, kW
    u = np.stack([raw[raw.day == d].utilization_gpu_pct.values for d in days])
    price = pd.read_csv(price_csv).price_usd_per_kwh.values
    return days, pit, u, price

def solve_day(pit, u, price, prated, theta=65, f=0.3, peak=True, window=None):
    pai = np.where(u > 0, pit - PIDLE, 0.0)                 # as in build_inputs.py
    ptr = BETA * (u >= theta) * pai                      # Eq. (6), training when utilization >= threshold
    pinf = pai - ptr
    sb = f * ptr                                          # shiftable training on its original schedule
    rest = PIDLE + pinf + (1 - f) * ptr
    ptot0 = (1 + ALPHA) * (rest + sb); pk = ptot0.max()
    caps = [np.full(288, f * ptr.max()), prated - rest] + ([pk / (1 + ALPHA) - rest] if peak else [])
    cap = np.minimum.reduce(caps).clip(0)
    E, s = sb.sum(), np.zeros(288)
    if window is not None:                                # benchmark: spread evenly over a fixed window
        idx = np.array(window); s[idx] = np.minimum(cap[idx], E / len(idx))
    rem = E - s.sum()
    for t in np.argsort(price, kind="stable"):            # merit order (Algorithm 1)
        if rem <= 1e-9: break
        a = min(cap[t] - s[t], rem); s[t] += a; rem -= a
    ptot = (1 + ALPHA) * (rest + s)
    return dict(train_MWh=ptr.sum() * DT / 1000, saving=(1 + ALPHA) * DT * (price * (sb - s)).sum(),
                shifted_kWh=np.clip(s - sb, 0, None).sum() * DT, peak_change_pct=100 * (ptot.max() - pk) / pk,
                ai_MWh=pai.sum() * DT / 1000)

def run_all(pit, u, price, **kw):
    prated = pit.max()
    return pd.DataFrame([solve_day(pit[k], u[k], price, prated, **kw) for k in range(len(pit))])

def summarize(df):
    lower = df.peak_change_pct < -1e-6
    return dict(train_share_of_AI_pct=100 * df.train_MWh.sum() / df.ai_MWh.sum(), mean_saving=df.saving.mean(),
                p5=np.percentile(df.saving, 5), p95=np.percentile(df.saving, 95),
                usd_per_MWh=1000 * df.saving.sum() / df.shifted_kWh.sum(), days_peak_lowered=int(lower.sum()),
                days_peak_raised=int((df.peak_change_pct > 1e-6).sum()))

if __name__ == "__main__":
    days, pit, u, price = load()
    here = ROOT / "results"
    thr = pd.DataFrame([dict(threshold=th, **summarize(run_all(pit, u, price, theta=th))) for th in (55, 60, 65, 70, 75)])
    thr.to_csv(here / "threshold_sensitivity.csv", index=False); print(thr.round(2).to_string(index=False))
    cs = np.array([np.take(price, range(i, i + 72), mode="wrap").mean() for i in range(288)])
    win = [(cs.argmin() + j) % 288 for j in range(72)]     # cheapest six-hour window
    bm = pd.DataFrame([dict(case="LP", **summarize(run_all(pit, u, price))),
                       dict(case="LP without peak limit", **summarize(run_all(pit, u, price, peak=False))),
                       dict(case="Cheapest 6-h window", **summarize(run_all(pit, u, price, window=win)))])
    bm.to_csv(here / "benchmarks.csv", index=False); print(bm.round(2).to_string(index=False))

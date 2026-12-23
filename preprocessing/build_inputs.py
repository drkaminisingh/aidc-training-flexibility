"""Build the model inputs from 5-minute facility and GPU-utilization data (Section III-A of the paper).

Input  : a 5-min table (CSV or XLSX) with columns
           timestamp, utilization_gpu_pct, total_load_w
         covering whole days (288 intervals each). See download_supercloud.md for how to obtain it.
Output : data/decomposition_5min.csv      all decomposition terms, W
         gams/Data_days_MC.xlsx           sheets train, inf (rows d1..dN, columns t1..t288, W) and dates
         gams/Data2.xlsx, gams/Data3.xlsx training and inference of the representative day (W)
         gams/Data.xlsx                   price profile from inputs/price_profile.csv ($/kWh)

Decomposition (Eqs. (1)-(6)):
  P_fac   = P_total (PUE - 1) / PUE,  P_IT = P_total - P_fac,  PUE = 1.2
  P_AI    = P_IT - P_idle where GPU utilization > 0, else 0
  P_train = beta * P_AI where GPU utilization >= threshold (65 %), else 0;  beta = 0.34
  P_inf   = P_AI - P_train

Usage: python preprocessing/build_inputs.py <5-min table> [--day 2021-04-10] [--idle-kw 18.6083799]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUE, BETA, THRESHOLD = 1.2, 0.34, 65.0


def decompose(df, idle_w):
    out = df[["timestamp", "utilization_gpu_pct", "total_load_w"]].copy()
    u = out.utilization_gpu_pct
    out["facility_load_w"] = out.total_load_w * (PUE - 1) / PUE
    out["total_it_load_w"] = out.total_load_w - out.facility_load_w
    out["ai_total_load_w"] = np.where(u > 0, out.total_it_load_w - idle_w, 0.0)
    out["ai_training_w"] = np.where(u >= THRESHOLD, BETA * out.ai_total_load_w, 0.0)
    out["ai_inference_w"] = out.ai_total_load_w - out.ai_training_w
    return out


def write_sheet(path, values, name):
    """One column of 288 values with labels t1..t288, header in row 1 (read by gdxxrw rng=Sheet1!A2:B289)."""
    pd.DataFrame({"t": [f"t{i}" for i in range(1, 289)], name: values}).to_excel(path, sheet_name="Sheet1", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--day", default="2021-04-10", help="representative day for GAMS Parts A and B")
    ap.add_argument("--idle-kw", type=float, default=18.6083799,
                    help="idle IT power, Eq. (4); the paper uses 18.608 kW")
    a = ap.parse_args()

    src = Path(a.table)
    df = pd.read_csv(src) if src.suffix.lower() == ".csv" else pd.read_excel(src, sheet_name=0)
    df["timestamp"] = pd.to_datetime(df.timestamp)
    dec = decompose(df, a.idle_kw * 1000)
    dec["day"] = dec.timestamp.dt.date
    counts = dec.groupby("day").size()
    days = [d for d in counts.index if counts[d] == 288]
    dropped = [str(d) for d in counts.index if counts[d] != 288]
    if dropped:
        print("left out (not 288 intervals):", ", ".join(dropped))
    dec = dec[dec.day.isin(days)]

    (ROOT / "data").mkdir(exist_ok=True)
    dec.drop(columns="day").to_csv(ROOT / "data" / "decomposition_5min.csv", index=False)

    cols = [f"t{i}" for i in range(1, 289)]
    rows = [f"d{k}" for k in range(1, len(days) + 1)]
    train = pd.DataFrame([dec[dec.day == d].ai_training_w.values for d in days], index=rows, columns=cols)
    inf = pd.DataFrame([dec[dec.day == d].ai_inference_w.values for d in days], index=rows, columns=cols)
    dates = pd.DataFrame({"day": rows, "date": [str(d) for d in days]})
    gams = ROOT / "gams"
    with pd.ExcelWriter(gams / "Data_days_MC.xlsx") as w:
        train.to_excel(w, sheet_name="train"); inf.to_excel(w, sheet_name="inf"); dates.to_excel(w, sheet_name="dates", index=False)

    rep = pd.Timestamp(a.day).date()
    if rep not in days:
        raise SystemExit(f"representative day {rep} is not among the complete days")
    r = dec[dec.day == rep]
    write_sheet(gams / "Data2.xlsx", r.ai_training_w.values, "P_train_W")
    write_sheet(gams / "Data3.xlsx", r.ai_inference_w.values, "P_inf_W")
    price = pd.read_csv(ROOT / "inputs" / "price_profile.csv")
    write_sheet(gams / "Data.xlsx", price.price_usd_per_kwh.values, "c_usd_per_kWh")
    print(f"{len(days)} complete days written; representative day {rep}")


if __name__ == "__main__":
    main()

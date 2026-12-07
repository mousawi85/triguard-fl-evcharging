"""Aggregate ACN-Data per-session time series into hourly site-level energy (kWh).

Energy per sample interval = I(A) * 208 V * dt(h) / 1000, dt capped at 10 min to
avoid bridging logging gaps. Also records the reported cumulative energy (when
present) for validation of the 208 V assumption.
"""
import sys, os, glob, gzip, json
import numpy as np
import pandas as pd
from multiprocessing import Pool

ROOT = sys.argv[1] if len(sys.argv) > 2 else None
OUT = sys.argv[2] if len(sys.argv) > 2 else None
V_NOM = 208.0
MAX_DT_H = 10 / 60

def process(path):
    try:
        df = pd.read_csv(path, usecols=[0, 1, 5], header=0,
                         names=["t", "I", "E"], compression="gzip")
    except Exception as e:
        return None
    if len(df) < 2:
        return None
    t = pd.to_datetime(df["t"], utc=True, errors="coerce")
    ok = t.notna().values
    t = t[ok]; I = df["I"].values[ok].astype(float); Erep = df["E"].values[ok]
    I = np.nan_to_num(I, nan=0.0).clip(0, 80)
    ts = (t - t.iloc[0]).dt.total_seconds().values / 3600.0  # hours
    dt = np.diff(ts).clip(0, MAX_DT_H)
    e = I[:-1] * V_NOM * dt / 1000.0  # kWh in each interval, attributed to start
    erep_s = pd.to_numeric(pd.Series(Erep), errors="coerce")
    if erep_s.notna().mean() > 0.5:      # meter-reported cumulative energy available
        ec = erep_s.ffill().fillna(0.0).values
        de = np.diff(ec)
        de[de < 0] = 0.0                  # counter reset at unplug
        de[de > 0.5] = 0.0                # guard against glitches (>0.5 kWh in one ~3 min sample)
        e = de
    hours = (t.iloc[:-1].dt.floor("h")).values
    s = pd.Series(e, index=hours).groupby(level=0).sum()
    erep = pd.to_numeric(pd.Series(Erep), errors="coerce")
    rep = float(erep.max()) if erep.notna().any() else np.nan
    return s, float(e.sum()), rep

def main():
    sites = {}
    for grp in sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d))):
        for loc in sorted(d for d in os.listdir(os.path.join(ROOT, grp)) if os.path.isdir(os.path.join(ROOT, grp, d))):
            sites[f"{grp}/{loc}"] = sorted(glob.glob(os.path.join(ROOT, grp, loc, "*.csv.gz")))
    os.makedirs(OUT, exist_ok=True)
    val = []
    with Pool(2) as pool:
        for site, files in sites.items():
            parts = []
            for i, r in enumerate(pool.imap_unordered(process, files, chunksize=64)):
                if r is None:
                    continue
                s, ecalc, erep = r
                parts.append(s)
                val.append((site, ecalc, erep))
            if not parts:
                continue
            hourly = pd.concat(parts).groupby(level=0).sum().sort_index()
            hourly.index = pd.DatetimeIndex(hourly.index, tz="UTC")
            name = site.replace("/", "__")
            hourly.rename("kWh").to_csv(os.path.join(OUT, f"{name}.csv"))
            print(site, len(files), "files", hourly.index.min(), hourly.index.max(),
                  round(hourly.sum(), 1), "kWh", flush=True)
    pd.DataFrame(val, columns=["site", "e_calc", "e_reported"]).to_csv(
        os.path.join(OUT, "_validation.csv"), index=False)

if __name__ == "__main__":
    main()

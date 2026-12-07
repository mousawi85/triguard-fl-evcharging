"""Build per-client hourly datasets from aggregated ACN-Data site loads."""
import os, json, sys
import numpy as np
import pandas as pd

HOURLY = "/home/claude/work/hourly"
OUT = "/home/claude/work/data"
TZ = "America/Los_Angeles"
START, END = "2018-11-01", "2020-02-29 23:00"   # pre-COVID window
MIN_SITE_KWH = 5000

CLIENT_NAMES = {
    "caltech__California_Garage_01": "Caltech-CA1",
    "caltech__California_Garage_02": "Caltech-CA2",
    "caltech__N_Wilson_Garage_01": "Caltech-NW",
    "caltech__S_Wilson_Garage_01": "Caltech-SW",
    "caltech__LIGO_01": "Caltech-LIGO",
    "jpl__Arroyo_Garage_01": "JPL",
    "office_01__Parking_Lot_01": "Office",
}

def main():
    os.makedirs(OUT, exist_ok=True)
    meta = {}
    for f in sorted(os.listdir(HOURLY)):
        if f.startswith("_"):
            continue
        key = f[:-4]
        s = pd.read_csv(os.path.join(HOURLY, f), index_col=0, parse_dates=True)["kWh"]
        s.index = pd.DatetimeIndex(s.index).tz_convert(TZ).tz_localize(None)
        s = s.groupby(level=0).sum()
        # active span of this site inside the study window
        s = s[(s.index >= START) & (s.index <= END)]
        if s.sum() < MIN_SITE_KWH:
            print("skip", key, round(s.sum(), 1)); continue
        idx = pd.date_range(s.index.min().floor("D"), pd.Timestamp(END), freq="h")
        s = s.reindex(idx, fill_value=0.0)
        # trim leading period with no activity for > 14 days (site not yet online)
        daily = s.resample("D").sum()
        active = daily[daily > 0]
        s = s[s.index >= active.index.min()]
        name = CLIENT_NAMES.get(key, key)
        s.rename("kWh").to_csv(os.path.join(OUT, f"{name}.csv"))
        # longest run of zero days (outage indicator)
        z = (daily[daily.index >= active.index.min()] == 0).astype(int).values
        run = best = 0
        for v in z:
            run = run + 1 if v else 0; best = max(best, run)
        meta[name] = dict(start=str(s.index.min()), end=str(s.index.max()), hours=len(s),
                          total_kWh=round(float(s.sum()), 1), mean_kWh_h=round(float(s.mean()), 3),
                          max_kWh_h=round(float(s.max()), 2), longest_zero_days=int(best))
        print(name, meta[name])
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)

if __name__ == "__main__":
    main()

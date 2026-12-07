"""Validate the current x 208 V fallback against meter-reported energy -> results/meter_validation.json (Supplementary Tables S2-S3)."""
import glob, random, json, numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = "/home/claude/ext/ACN-Data-Static/time series data"
def f(path):
    try: df = pd.read_csv(path, usecols=[0,1,5], header=0, names=["t","I","E"], compression="gzip")
    except Exception: return None
    t = pd.to_datetime(df["t"], utc=True, errors="coerce"); ok = t.notna().values
    t = t[ok]; I = np.nan_to_num(df["I"].values[ok].astype(float)).clip(0,80); E = pd.to_numeric(df["E"][ok], errors="coerce")
    if E.notna().mean() <= 0.5 or len(t) < 2: return None
    ts = (t - t.iloc[0]).dt.total_seconds().values/3600; dt = np.diff(ts).clip(0, 10/60)
    ecur = float((I[:-1]*208*dt/1000).sum())
    de = np.diff(E.ffill().fillna(0).values); de[de<0]=0; de[de>0.5]=0
    return ecur, float(de.sum())
random.seed(0); out={}
for site in ["caltech/California_Garage_01","caltech/California_Garage_02","caltech/S_Wilson_Garage_01","jpl/Arroyo_Garage_01","office_01/Parking_Lot_01"]:
    fs = sorted(glob.glob(f"{ROOT}/{site}/*.gz")); fs = random.sample(fs, min(1500, len(fs)))
    with Pool(1) as p: r = [x for x in p.map(f, fs) if x and x[1] > 0.5]
    a = np.array(r); ratio=a[:,0].sum()/a[:,1].sum(); per=a[:,0]/a[:,1]
    rng=np.random.default_rng(0); bs=[]
    for _ in range(2000):
        i=rng.integers(0,len(a),len(a)); bs.append(a[i,0].sum()/a[i,1].sum())
    out[site]=dict(n=len(a), ratio=ratio, ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],
                   med=float(np.median(per)), q1=float(np.percentile(per,25)), q3=float(np.percentile(per,75)),
                   within10=float(np.mean(np.abs(per-1)<0.10)))
    print(site, {k:(round(v,3) if isinstance(v,float) else v) for k,v in out[site].items()}, flush=True)
v=pd.read_csv("/home/claude/work/hourly/_validation.csv")
for s,g in v.groupby("site"):
    fb=g.e_reported.isna(); out.setdefault(s,{})["fallback_energy_share"]=float(g.e_calc[fb].sum()/g.e_calc.sum()); out[s]["fallback_session_share"]=float(fb.mean())
    print(s, "fallback energy share", round(out[s]["fallback_energy_share"],3), "sessions", round(out[s]["fallback_session_share"],3))
json.dump(out, open("/home/claude/work/results/meter_validation.json","w"), indent=1)

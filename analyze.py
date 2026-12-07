"""Aggregate results across seeds. Usage: python analyze.py <block>"""
import json, sys, re, numpy as np, collections
RES = "/home/claude/work/results"

def load(block):
    out = collections.defaultdict(list)
    for l in open(f"{RES}/{block}.jsonl"):
        r = json.loads(l); k = r["key"]
        out[re.sub(r"_s\d+$", "", k)].append(r)
    return out

def ms(vals): return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"

def base():
    d = load("base")
    nv = d["naive"][0]["res"]
    print("naive", {k: round(v["_avg"]["nmae"], 3) for k, v in nv.items()})
    for k, v in nv.items(): print(" ", k, {n: round(x["nmae"], 3) for n, x in v.items()})
    rows = {}
    for reg in ["local", "central", "fedavg"]:
        recs = d[reg]
        variants = [("glob", "FedAvg global"), ("pers", "FedAvg personalised")] if reg == "fedavg" else [("res", reg)]
        for field, name in variants:
            ev = [r[field] for r in recs]
            rows[name] = ev
            clients = [c for c in ev[0]["clean"] if c != "_avg"]
            print(f"\n{name} (n={len(ev)})")
            print("  clean NMAE", ms([e["clean"]["_avg"]["nmae"] for e in ev]), " MAE kWh", ms([e["clean"]["_avg"]["mae"] for e in ev]),
                  " RMSE", ms([e["clean"]["_avg"]["rmse"] for e in ev]))
            print("  per-client clean NMAE", {c: ms([e["clean"][c]["nmae"] for e in ev]) for c in clients})
            print("  per-client clean MAE kWh", {c: round(np.mean([e["clean"][c]["mae"] for e in ev]), 2) for c in clients})
            for a in [k for k in ev[0] if k != "clean"]:
                print(f"  {a:12s} NMAE {ms([e[a]['_avg']['nmae'] for e in ev])}  bias {ms([e[a]['_avg']['bias'] for e in ev])}")
    return rows

def generic(block):
    d = load(block)
    for k, recs in sorted(d.items()):
        for field in ["glob", "pers"]:
            ev = [r[field] for r in recs]
            s = {a: ms([e[a]["_avg"]["nmae"] for e in ev]) for a in ev[0]}
            b = {a: round(np.mean([e[a]["_avg"]["bias"] for e in ev]), 2) for a in ev[0]}
            print(f"{k:22s} {field} n={len(ev)} NMAE {s}  bias {b}")
        if "sigma" in recs[0]: print("   sigma", {n: round(v, 3) for n, v in recs[0]["sigma"].items()})

if __name__ == "__main__":
    b = sys.argv[1]
    base() if b == "base" else generic(b)

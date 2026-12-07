"""R2-3 (round 3): persistence and seasonal-naive forecasts under the same bounded input manipulation.
Persistence predicts the last reading (t-1); seasonal-naive the reading 24 h earlier (first entry of the 24-hour window).
Worst case for an L_inf budget b on the attacked readings (perturbed readings clipped at zero, as for the models):
the attacker shifts the reading the forecast uses by +b or -b, whichever gives the larger absolute error.
PGD (full window, budget rho) can shift both readings; FDI (last 3 h, budget 3 rho) reaches only the last reading, so it
leaves seasonal-naive unchanged; demand inflation (maximise the forecast) adds +rho to the used reading.
Output: results/naive_attack.json"""
import sys, json, numpy as np, torch
sys.path.insert(0, "/home/claude/work"); import lib
C = lib.load_clients(); RHO = [0.0, 0.02, 0.05, 0.10, 0.20]
def nm(p, Y, s): e = (p - Y)*s; return dict(nmae=float(e.abs().mean()/(Y.mean()*s)), bias=float(e.mean()))
def worst(x, Y, b):
    up, dn = (x + b).clamp(min=0), (x - b).clamp(min=0)
    return torch.where((up - Y).abs() >= (dn - Y).abs(), up, dn)
out = {}
for name, idx in [("persistence", -1), ("seasonal24", 0)]:
    for att in ["pgd", "fdi3", "inflate"]:
        for r in RHO:
            per = {}
            for n, c in C.items():
                X, Y, s = c["Xte"], c["Yte"], c["scale"]; x = X[:, idx, 0]
                if att == "pgd": p = worst(x, Y, r)
                elif att == "fdi3": p = worst(x, Y, 3*r) if idx == -1 else x
                else: p = (x + r).clamp(min=0)
                per[n] = nm(p, Y, s)
            out[f"{name}|{att}|{r}"] = dict(sites=per, nmae=float(np.mean([v["nmae"] for v in per.values()])), bias=float(np.mean([v["bias"] for v in per.values()])))
            print(name, att, r, round(out[f"{name}|{att}|{r}"]["nmae"], 3), round(out[f"{name}|{att}|{r}"]["bias"], 2))
json.dump(out, open("/home/claude/work/results/naive_attack.json", "w"), indent=1)

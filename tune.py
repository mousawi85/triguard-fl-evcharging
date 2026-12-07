"""Tune the FedAvg training budget on VALIDATION error only. Usage: python tune.py <variant>"""
import sys, copy, json, numpy as np, torch, lib
C = lib.load_clients()
v = sys.argv[1]
cfg = {"r30e1": dict(rounds=30, local_epochs=1, lr=3e-3),
       "r40e2": dict(rounds=40, local_epochs=2, lr=3e-3),
       "r40e2lr1": dict(rounds=40, local_epochs=2, lr=1e-3),
       "r60e3lr1": dict(rounds=60, local_epochs=3, lr=1e-3)}[v.split("+")[0]]
bs = 256 if "+bs256" in v else 128
m, h = lib.federated(C, seed=0, bs=bs, **cfg)
def val(mm): return {n: round(lib.metrics(mm, c, split="va")["nmae"], 4) for n, c in C.items()}
out = {"global": val(m)}
if "+ft" in v:   # personalisation: a few local epochs from the global model, early-stopped on local val
    ft = {}
    for n, c in C.items():
        best, bv = copy.deepcopy(m), lib.metrics(m, c, split="va")["nmae"]
        mm = copy.deepcopy(m); g = torch.Generator().manual_seed(0)
        for e in range(5):
            lib.local_train(mm, c["Xtr"], c["Ytr"], 1, 1e-3, rng=g)
            vv = lib.metrics(mm, c, split="va")["nmae"]
            if vv < bv: bv, best = vv, copy.deepcopy(mm)
        ft[n] = round(bv, 4)
    out["ft"] = ft
for k, d in out.items():
    print(v, k, d, "avg", round(float(np.mean(list(d.values()))), 4), flush=True)

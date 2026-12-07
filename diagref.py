"""Non-DP reference for the update-coherence diagnostic (seed 0, median, no attack and sign flipping)."""
import json, numpy as np, lib
C = lib.load_clients(); out = {}
for pn in ["none", "signflip"]:
    mal = None if pn == "none" else dict(name="Caltech-SW", kind="signflip", lam=4.0)
    lib.federated(C, rounds=40, local_epochs=2, lr=3e-3, bs=256, rule="median", malicious=mal, select=False, seed=0)
    dg = lib.LAST_RUN["diag"]
    out[pn] = {k: float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None for k, v in dg.items()}
    print(pn, out[pn], "ratio", round(out[pn]["honest_mean_norm"] / out[pn]["honest_norm"], 2), flush=True)
json.dump(out, open("results/diagref.json", "w"))

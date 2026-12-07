"""Per-client DP accounting (q, T, sigma, achieved epsilon) -> results/dp_accounting.json (Supplementary Table S4)."""
import lib, json
C = lib.load_clients(); rows = []
for n, c in C.items():
    ntr = len(c["Xtr"]); q = min(1.0, 256/ntr); steps = 40*int(round(2/q))
    for eps in [8.0, 4.0, 2.0, 1.0]:
        s = lib.sigma_for_eps(eps, q, steps); ach = lib.dp_epsilon(q, s, steps)
        rows.append(dict(client=n, n_train=ntr, n_val=len(c["Xva"]), n_test=len(c["Xte"]), q=q, steps=steps, eps=eps, sigma=s, eps_achieved=ach))
json.dump(rows, open("results/dp_accounting.json", "w"), indent=1)

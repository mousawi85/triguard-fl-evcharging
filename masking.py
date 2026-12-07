"""Gradient-masking diagnostics (Athalye et al. 2018 style) for the DP and adversarially trained models.
For each saved GLOBAL model (3 seeds) and eps=0.05 on the test windows of all 5 sites:
  pgd10      : the paper's attack (10 steps, 1 random start)
  pgd100r3   : 100 steps, 3 random restarts (keep worst per sample)
  transfer   : PGD-100 examples crafted on the NON-private FedAvg model of the same seed, applied to the target
  spsa       : gradient-free SPSA attack (100 iterations, 16 samples / iteration), L_inf projected
If DP's advantage were due to gradient masking, the stronger / transfer / gradient-free attacks would
close the gap to the non-private model. Output: results/masking.json"""
import json, sys, numpy as np, torch, lib
torch.set_num_threads(1)
C = lib.load_clients()
EPS = 0.05
NAMES = ["fedavg", "dp8.0", "dp4.0", "dp2.0", "dp1.0", "at"]

def load(name, s):
    m = lib.Forecaster(); m.load_state_dict(torch.load(f"/home/claude/work/models/{name}_s{s}.pt")); m.eval(); return m

def sqerr(m, X, Y):
    with torch.no_grad(): return (m(X) - Y) ** 2

def pgd_strong(m, X, Y, steps=100, restarts=3):
    best = X.clone(); best_e = sqerr(m, X, Y)
    for r in range(restarts):
        xa = lib.perturb(m, X, Y, EPS, "pgd", steps=steps)
        e = sqerr(m, xa, Y); upd = e > best_e
        best[upd] = xa[upd]; best_e = torch.where(upd, e, best_e)
    return best

def spsa(m, X, Y, iters=100, n=16, delta=0.01, lr=0.01, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros_like(X); mask[..., 0] = 1
    xa = X.clone()
    for _ in range(iters):
        est = torch.zeros_like(X)
        for _ in range(n // 2):
            v = (torch.randint(0, 2, X.shape, generator=g).float() * 2 - 1) * mask
            lp = sqerr(m, (xa + delta * v), Y); lm = sqerr(m, (xa - delta * v), Y)
            est += ((lp - lm) / (2 * delta)).view(-1, 1, 1) * v
        xa = xa + lr * est.sign() * mask
        xa = torch.max(torch.min(xa, X + EPS * mask), X - EPS * mask)
        xa[..., 0] = xa[..., 0].clamp(min=0)
    return xa

def nmae(m, c, X):
    with torch.no_grad(): p = m(X).clamp(min=0)
    s = c["scale"]; return float(((p - c["Yte"]) * s).abs().mean() / (c["Yte"].abs().mean() * s))

seeds = [int(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2"])]
out = {}
for s in seeds:
    src = load("fedavg", s)
    for n, c in C.items():
        X, Y = c["Xte"], c["Yte"]
        Xtr = pgd_strong(src, X, Y, steps=100, restarts=1)   # transfer source examples
        for name in NAMES:
            m = load(name, s)
            r = out.setdefault(name, {}).setdefault(str(s), {})
            r.setdefault("clean", []).append(nmae(m, c, X))
            r.setdefault("pgd10", []).append(nmae(m, c, lib.perturb(m, X, Y, EPS, "pgd", steps=10)))
            r.setdefault("pgd100r3", []).append(nmae(m, c, pgd_strong(m, X, Y)))
            r.setdefault("transfer", []).append(nmae(m, c, Xtr))
            r.setdefault("spsa", []).append(nmae(m, c, spsa(m, X, Y, seed=s)))
        print("seed", s, "site", n, "done", flush=True)
json.dump(out, open(f"/home/claude/work/results/masking_{'_'.join(map(str, seeds))}.json", "w"))
for name in NAMES:
    print(name, {k: round(float(np.mean([np.mean(out[name][str(s)][k]) for s in seeds])), 3) for k in ["clean", "pgd10", "pgd100r3", "transfer", "spsa"]})

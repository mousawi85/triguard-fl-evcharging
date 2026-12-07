"""Mean L1 norm of the gradient of the forecast w.r.t. the 24-h load history (test windows, global models).
Usage: python sensitivity.py name1 name2 ...   (model files models/<name>_s{0,1,2}.pt)"""
import sys, torch, numpy as np, lib
C = lib.load_clients()

def sens(m):
    v = []
    for c in C.values():
        X = c["Xte"].clone().requires_grad_(True); m.eval()
        g, = torch.autograd.grad(m(X).sum(), X)
        v.append(g[..., 0].abs().sum(1).mean().item())
    return float(np.mean(v))

for name in sys.argv[1:]:
    r = []
    for s in [0, 1, 2]:
        m = lib.Forecaster(); m.load_state_dict(torch.load(f"models/{name}_s{s}.pt")); r.append(sens(m))
    print(name, round(np.mean(r), 3), round(np.std(r), 3))

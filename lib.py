"""Core library: data windows, GRU forecaster, federated training (FedAvg + robust
aggregators), local DP-SGD with RDP accounting, evasion attacks (FGSM/PGD/FDI),
and poisoning clients. Everything runs on CPU."""
import os, json, math, copy, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.func import functional_call, vmap, grad

DATA = "/home/claude/work/data"
LOOKBACK = 24
torch.set_num_threads(int(os.environ.get("NT", 1)))

# ----------------------------------------------------------------- data
def load_clients(names=None):
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    names = names or list(meta.keys())
    clients = {}
    for n in names:
        s = pd.read_csv(os.path.join(DATA, f"{n}.csv"), index_col=0, parse_dates=True)["kWh"]
        clients[n] = make_windows(s)
    return clients

def calendar(idx):
    h = idx.hour.values; d = idx.dayofweek.values
    return np.stack([np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24),
                     np.sin(2*np.pi*d/7), np.cos(2*np.pi*d/7),
                     (d >= 5).astype(float)], 1)

def make_windows(s, train=0.7, val=0.1):
    y = s.values.astype(np.float32)
    n = len(y); ntr = int(n*train); nva = int(n*val)
    scale = float(np.percentile(y[:ntr], 99.5)) or 1.0   # train-only statistic
    yn = y / scale
    cal = calendar(s.index).astype(np.float32)
    X, Y = [], []
    for t in range(LOOKBACK, n):
        X.append(np.concatenate([yn[t-LOOKBACK:t, None], cal[t-LOOKBACK+1:t+1]], 1))
        Y.append(yn[t])
    X = torch.tensor(np.array(X)); Y = torch.tensor(np.array(Y))
    a = ntr - LOOKBACK; b = a + nva
    return dict(scale=scale, Xtr=X[:a], Ytr=Y[:a], Xva=X[a:b], Yva=Y[a:b],
                Xte=X[b:], Yte=Y[b:], mean=float(y.mean()))

# ----------------------------------------------------------------- model
class GRUCell(nn.Module):
    """Explicit GRU cell (vmap-friendly for per-sample DP gradients)."""
    def __init__(self, i, h):
        super().__init__()
        self.x2h = nn.Linear(i, 3*h); self.h2h = nn.Linear(h, 3*h); self.h = h
    def forward(self, x, h):
        gx = self.x2h(x); gh = self.h2h(h)
        rx, zx, nx = gx.chunk(3, -1); rh, zh, nh = gh.chunk(3, -1)
        r = torch.sigmoid(rx + rh); z = torch.sigmoid(zx + zh)
        nn_ = torch.tanh(nx + r*nh)
        return (1-z)*nn_ + z*h

class Forecaster(nn.Module):
    def __init__(self, i=6, h=32):
        super().__init__()
        self.cell = GRUCell(i, h); self.head = nn.Sequential(nn.Linear(h, 16), nn.ReLU(), nn.Linear(16, 1))
        self.hdim = h
    def forward(self, x):                      # x: (B, L, F) or (L, F)
        single = x.dim() == 2
        if single: x = x[None]
        h = x.new_zeros(x.shape[0], self.hdim)
        for t in range(x.shape[1]):
            h = self.cell(x[:, t], h)
        out = self.head(h).squeeze(-1)
        return out[0] if single else out

def get_vec(m): return torch.cat([p.detach().reshape(-1) for p in m.parameters()])
def set_vec(m, v):
    i = 0
    for p in m.parameters():
        k = p.numel(); p.data.copy_(v[i:i+k].view_as(p)); i += k

# ----------------------------------------------------------------- attacks (evasion)
LOAD = 0  # only the load channel is attackable (calendar is public / deterministic)

def _mask(x, k=None):
    m = torch.zeros_like(x);
    if k is None: m[..., LOAD] = 1
    else: m[..., -k:, LOAD] = 1
    return m

def perturb(model, x, y, eps, kind="pgd", steps=10, k=None, target=None):
    """eps: L_inf budget in normalised load units (fraction of site scale).
    kind: noise | fgsm | pgd.  k: only last k hours (FDI on recent meter data).
    target: None -> maximise squared error; 'up' -> maximise forecast (inflation)."""
    if eps <= 0: return x
    m = _mask(x, k)
    if kind == "noise":
        d = (torch.rand_like(x)*2-1)*eps*m
        return torch.clamp(x + d, min=None) if False else _clip_phys(x, x + d, m)
    was = model.training; model.eval()
    xa = x.clone()
    if kind == "pgd":
        xa = _clip_phys(x, xa + (torch.rand_like(x)*2-1)*eps*m, m)
    n_it = 1 if kind == "fgsm" else steps
    alpha = eps if kind == "fgsm" else 2.5*eps/steps
    for _ in range(n_it):
        xa.requires_grad_(True)
        p = model(xa)
        loss = p.sum() if target == "up" else ((p - y)**2).sum()
        g, = torch.autograd.grad(loss, xa)
        xa = xa.detach() + alpha*g.sign()*m
        xa = torch.max(torch.min(xa, x + eps*m), x - eps*m)
        xa = _clip_phys(x, xa, m)
    model.train(was)
    return xa.detach()

def _clip_phys(x, xa, m):
    # energy cannot be negative: keep load channel >= 0
    xa = xa.clone(); xa[..., LOAD] = xa[..., LOAD].clamp(min=0)
    return xa

# ----------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, X, bs=2048):
    model.eval()
    return torch.cat([model(X[i:i+bs]) for i in range(0, len(X), bs)])

def metrics(model, c, attack=None, split="te"):
    X, Y = c["X"+split], c["Y"+split]
    if attack is not None:
        X = torch.cat([attack(model, X[i:i+1024], Y[i:i+1024]) for i in range(0, len(X), 1024)])
    p = predict(model, X).clamp(min=0)
    s = c["scale"]
    err = (p - Y)*s
    return dict(mae=float(err.abs().mean()), rmse=float((err**2).mean().sqrt()),
                bias=float(err.mean()), nmae=float(err.abs().mean()/(Y.abs().mean()*s + 1e-9)))

def eval_all(model, clients, attack=None, split="te"):
    r = {n: metrics(model, c, attack, split) for n, c in clients.items()}
    r["_avg"] = {k: float(np.mean([v[k] for n, v in r.items() if not n.startswith("_")])) for k in ["mae", "rmse", "bias", "nmae"]}
    return r

# ----------------------------------------------------------------- local training
def local_train(model, X, Y, epochs=1, lr=3e-3, bs=128, adv=None, dp=None, rng=None, poison=None):
    """adv: dict(eps, steps, ratio) PGD adversarial training.
    dp: dict(clip, sigma, q) DP-SGD with Poisson sampling rate q.
    poison: callable(X, Y) -> (X, Y) data poisoning."""
    if poison is not None: X, Y = poison(X, Y)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X); steps = 0
    g = rng or torch.Generator().manual_seed(0)
    if dp is None:
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                idx = perm[i:i+bs]; xb, yb = X[idx], Y[idx]
                if adv: xb = _adv_mix(model, xb, yb, adv)
                opt.zero_grad(); loss = ((model(xb) - yb)**2).mean(); loss.backward(); opt.step(); steps += 1
        return steps
    # ---- DP-SGD (per-sample clipping + Gaussian noise, Poisson subsampling)
    params = {k: v.detach() for k, v in model.named_parameters()}
    def loss_fn(p, x, y):
        return (functional_call(model, p, (x,)) - y)**2
    ps_grad = vmap(grad(loss_fn), in_dims=(None, 0, 0))
    q, C, sig = dp["q"], dp["clip"], dp["sigma"]
    n_steps = int(round(epochs/q))
    for _ in range(n_steps):
        sel = torch.rand(n, generator=g) < q
        xb, yb = X[sel], Y[sel]
        exp_b = q*n
        params = {k: v.detach() for k, v in model.named_parameters()}
        if len(xb) == 0:
            gsum = {k: torch.zeros_like(v) for k, v in params.items()}
        else:
            if adv: xb = _adv_mix(model, xb, yb, adv)
            gs = ps_grad(params, xb, yb)
            norms = torch.sqrt(sum((v.reshape(len(xb), -1)**2).sum(1) for v in gs.values()))
            f = (C/(norms+1e-12)).clamp(max=1.0)
            gsum = {k: (v*f.view(-1, *[1]*(v.dim()-1))).sum(0) for k, v in gs.items()}
        opt.zero_grad()
        for k, p in model.named_parameters():
            noise = torch.normal(0, sig*C, size=p.shape, generator=g)
            p.grad = (gsum[k] + noise)/exp_b
        opt.step(); steps += 1
    return steps

def _adv_mix(model, xb, yb, adv):
    k = int(len(xb)*adv.get("ratio", 0.5))
    if k == 0: return xb
    eps = adv["eps"]*torch.rand(1).item() if adv.get("random_eps", True) else adv["eps"]
    xa = perturb(model, xb[:k], yb[:k], eps, "pgd", steps=adv.get("steps", 5))
    return torch.cat([xa, xb[k:]])

# ----------------------------------------------------------------- aggregation
def aggregate(updates, weights, rule="fedavg", f=1, clip_norm=None):
    U = torch.stack(updates); w = torch.tensor(weights, dtype=torch.float32); w = w/w.sum()
    if clip_norm is not None:
        nr = U.norm(dim=1, keepdim=True); U = U*torch.clamp(clip_norm/(nr+1e-12), max=1.0)
    if rule == "fedavg": return (w[:, None]*U).sum(0)
    if rule == "median": return U.median(0).values
    if rule == "trimmed":
        s = U.sort(0).values; return s[f:len(U)-f].mean(0)
    if rule == "krum":
        n = len(U); d = torch.cdist(U, U)**2
        sc = torch.stack([d[i][torch.arange(n) != i].sort().values[:n-f-2].sum() for i in range(n)])
        LAST_RUN.setdefault("krum_sel", []).append(int(sc.argmin()))
        return U[sc.argmin()]
    if rule == "cliptrim":   # clip every update to the median norm, then coordinate-wise trimmed mean
        nr = U.norm(dim=1); c = nr.median()
        U = U*torch.clamp(c/(nr+1e-12), max=1.0)[:, None]
        s = U.sort(0).values; return s[f:len(U)-f].mean(0)
    if rule == "normclip":   # clip every update to the median norm, then average
        nr = U.norm(dim=1); c = nr.median()
        U = U*torch.clamp(c/(nr+1e-12), max=1.0)[:, None]
        return (w[:, None]*U).sum(0)
    raise ValueError(rule)

# ----------------------------------------------------------------- federated training
_SIG = {}
LAST_RUN = {}   # per-run diagnostics (Krum selections, malicious index)
def federated(clients, rounds=40, local_epochs=1, lr=3e-3, rule="fedavg", adv=None, dp=None,
              malicious=None, seed=0, log=False, f=1, select=True, bs=128, mom=0.0):
    """malicious: dict(name, kind, **params) ; kinds:
       'scale_label' (data poisoning, Y*(1+kappa)), 'signflip' (update -lam*Delta),
       'boost' (inflation data poisoning + update scaled by lam)."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    gm = Forecaster(); names = list(clients)
    LAST_RUN.clear()
    if malicious is not None: LAST_RUN["mal_idx"] = names.index(malicious["name"])
    ADAPT = malicious is not None and malicious["kind"] in ("alie", "ipm")
    gen = torch.Generator().manual_seed(seed)
    best, best_val, hist = None, 1e9, []
    M = {}   # client momentum (EMA of the client's own released updates; post-processing of DP outputs)
    for r in range(rounds):
        gvec = get_vec(gm); ups, ws = [], []
        for n in names:
            c = clients[n]; lm = copy.deepcopy(gm)
            is_mal = malicious is not None and malicious["name"] == n
            poison = None
            if is_mal and malicious["kind"] in ("scale_label", "boost"):
                kap = malicious.get("kappa", 1.0)
                poison = lambda X, Y, kap=kap: (X, Y*(1+kap))
            dpc = None
            if dp is not None:
                dpc = dict(dp); dpc["q"] = min(1.0, dp["batch"]/len(c["Xtr"]))
                if "eps" in dp:   # calibrate sigma per client for target (eps, delta)
                    key = (n, dp["eps"])
                    if key not in _SIG:
                        steps_total = rounds*int(round(local_epochs/dpc["q"]))
                        _SIG[key] = sigma_for_eps(dp["eps"], dpc["q"], steps_total, dp.get("delta", 1e-5))
                    dpc["sigma"] = _SIG[key]
            if is_mal and ADAPT:          # omniscient adaptive attacker: crafted after seeing honest updates
                ups.append(None); ws.append(len(c["Xtr"])); continue
            local_train(lm, c["Xtr"], c["Ytr"], local_epochs, lr, bs=bs, adv=None if is_mal else adv,
                        dp=dpc if (not is_mal or malicious.get("dp_attacker")) else None, rng=gen, poison=poison)
            u = get_vec(lm) - gvec
            if is_mal and malicious["kind"] == "signflip": u = -malicious.get("lam", 4.0)*u
            if is_mal and malicious["kind"] == "boost": u = malicious.get("lam", 4.0)*u
            if mom > 0 and not is_mal:
                M[n] = u if n not in M else mom*M[n] + (1-mom)*u
                u = M[n]
            ups.append(u); ws.append(len(c["Xtr"]))
        if ADAPT:
            H = torch.stack([u for u in ups if u is not None]); mu, sd = H.mean(0), H.std(0)
            if malicious["kind"] == "alie": mal_u = mu - malicious.get("z", 0.2533)*sd   # z for n=5, f=1
            else: mal_u = -malicious.get("eps_ipm", 0.1)*mu
            ups = [mal_u if u is None else u for u in ups]
        agg = aggregate(ups, ws, rule, f=f)
        # diagnostics for the DP x robust-aggregation mechanism (cheap; no effect on training)
        mi = LAST_RUN.get("mal_idx")
        Hn = torch.stack([u for i, u in enumerate(ups) if i != mi])
        hm = Hn.mean(0)
        dg = LAST_RUN.setdefault("diag", {"honest_norm": [], "honest_mean_norm": [], "mal_norm": [], "cos_agg_honest": []})
        dg["honest_norm"].append(float(Hn.norm(dim=1).mean()))
        dg["honest_mean_norm"].append(float(hm.norm()))
        dg["mal_norm"].append(float(ups[mi].norm()) if mi is not None else None)
        dg["cos_agg_honest"].append(float(torch.nn.functional.cosine_similarity(agg, hm, dim=0)))
        # second-round diagnostics: signed progress of the aggregate along the honest mean and along the attacker's update
        dg.setdefault("proj_honest", []).append(float(agg @ hm / (hm.norm() + 1e-12)))
        dg.setdefault("proj_mal", []).append(float(agg @ ups[mi] / (ups[mi].norm() + 1e-12)) if mi is not None else None)
        dg.setdefault("hm_norm", []).append(float(hm.norm()))
        set_vec(gm, gvec + agg)
        # model selection on benign validation data only
        benign = {n: c for n, c in clients.items() if not (malicious and malicious["name"] == n)}
        v = np.mean([metrics(gm, c, split="va")["nmae"] for c in benign.values()])
        hist.append(v)
        if (not select) or v < best_val: best_val, best = v, copy.deepcopy(gm)
        if log: print(r, round(v, 4), flush=True)
    return best, hist

def train_single(X, Y, Xva, Yva, scale, epochs=40, lr=3e-3, adv=None, seed=0, patience=8, bs=256):
    torch.manual_seed(seed); m = Forecaster(); gen = torch.Generator().manual_seed(seed)
    best, bv, bad = None, 1e9, 0
    c = dict(Xva=Xva, Yva=Yva, scale=scale)
    for e in range(epochs):
        local_train(m, X, Y, 1, lr, bs=bs, adv=adv, rng=gen)
        v = metrics(m, c, split="va")["nmae"]
        if v < bv: bv, best, bad = v, copy.deepcopy(m), 0
        else:
            bad += 1
            if bad >= patience: break
    return best

# ----------------------------------------------------------------- privacy accounting
def dp_epsilon(q, sigma, steps, delta=1e-5):
    from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
    orders = [1 + x/10.0 for x in range(1, 100)] + list(range(12, 64)) + [80, 128, 256, 512, 1024]
    rdp = compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=orders)
    eps, _ = get_privacy_spent(orders=orders, rdp=rdp, delta=delta)
    return float(eps)

def sigma_for_eps(target, q, steps, delta=1e-5):
    lo, hi = 0.3, 50.0
    for _ in range(40):
        mid = (lo+hi)/2
        if dp_epsilon(q, mid, steps, delta) > target: lo = mid
        else: hi = mid
    return hi

def finetune(model, c, epochs=5, lr=1e-3, seed=0, adv=None):
    """Local personalisation: a few epochs from the global model, early-stopped on LOCAL validation.
    The fine-tuned model never leaves the site."""
    best, bv = copy.deepcopy(model), metrics(model, c, split="va")["nmae"]
    m = copy.deepcopy(model); g = torch.Generator().manual_seed(seed)
    for e in range(epochs):
        local_train(m, c["Xtr"], c["Ytr"], 1, lr, bs=256, adv=adv, rng=g)
        v = metrics(m, c, split="va")["nmae"]
        if v < bv: bv, best = v, copy.deepcopy(m)
    return best

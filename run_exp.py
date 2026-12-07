"""Experiment runner (v2: personalised FedAvg). Usage: python run_exp.py <block> [seeds]
Blocks: base | dp | advtrain | poison | proposed
Every finished configuration is appended to results/<block>.jsonl so runs resume.
Each federated model is evaluated twice: the shared GLOBAL model, and the PERSONALISED
model (global + local fine-tuning, early-stopped on local validation; it never leaves the site)."""
import sys, json, os, time, copy
import numpy as np, torch
import lib

RES = "/home/claude/work/results"; MODELS = "/home/claude/work/models"
os.makedirs(RES, exist_ok=True); os.makedirs(MODELS, exist_ok=True)
FL = dict(rounds=40, local_epochs=2, lr=3e-3, bs=256)
DP = lambda eps: dict(eps=eps, clip=1.0, batch=256)
AT = dict(eps=0.1, steps=3, ratio=0.5)
SEEDS = [int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0", "1", "2"])]
EPS_GRID = [0.02, 0.05, 0.10, 0.20]
CLIENTS = lib.load_clients()
MAL = "Caltech-SW"
T0 = float(os.environ.get("CHUNK_T0", time.time())); CUTOFF = float(os.environ.get("CUTOFF_MIN", 1e9))*60
BENIGN = {n: c for n, c in CLIENTS.items() if n != MAL}

def claim(block, key):
    """Atomic per-config lock so parallel chunks never run the same configuration."""
    os.makedirs(f"{RES}/locks", exist_ok=True)
    if time.time() - T0 > CUTOFF:   # never claim a config we will not run
        print("CUTOFF reached, exiting cleanly", flush=True); sys.exit(3)
    try:
        os.close(os.open(f"{RES}/locks/{block}__{key}", os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError:
        return False

def done(block):
    p = f"{RES}/{block}.jsonl"
    return {json.loads(l)["key"] for l in open(p)} if os.path.exists(p) else set()

def save(block, key, rec):
    rec["key"] = key
    with open(f"{RES}/{block}.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    print(block, key, json.dumps(rec.get("summary", {})), flush=True)

def attack_fns():
    A = {"clean": None}
    for e in EPS_GRID:
        A[f"noise@{e}"] = (lambda e: lambda m, x, y: lib.perturb(m, x, y, e, "noise"))(e)
        A[f"fgsm@{e}"] = (lambda e: lambda m, x, y: lib.perturb(m, x, y, e, "fgsm"))(e)
        A[f"pgd@{e}"] = (lambda e: lambda m, x, y: lib.perturb(m, x, y, e, "pgd", steps=10))(e)
        A[f"fdi3@{e}"] = (lambda e: lambda m, x, y: lib.perturb(m, x, y, 3*e, "pgd", steps=10, k=3))(e)
        A[f"inflate@{e}"] = (lambda e: lambda m, x, y: lib.perturb(m, x, y, e, "pgd", steps=10, target="up"))(e)
    return A
ATT = attack_fns()
SHORT = ["clean", "pgd@0.05", "pgd@0.1", "fdi3@0.05", "inflate@0.1"]

def evaluate(models, clients, keys):
    """models: dict client->model (personalised) or a single model (global)."""
    out = {}
    for a in keys:
        r = {n: lib.metrics(models[n] if isinstance(models, dict) else models, c, ATT[a]) for n, c in clients.items()}
        r["_avg"] = {q: float(np.mean([v[q] for v in r.values()])) for q in ["mae", "rmse", "bias", "nmae"]}
        out[a] = r
    return out

def personalise(gm, clients, seed, adv=None):
    return {n: lib.finetune(gm, c, seed=seed, adv=adv) for n, c in clients.items()}

def summ(ev): return {a: round(ev[a]["_avg"]["nmae"], 4) for a in ev}


def run_fl(name, seed, keys, clients_eval=None, ft_adv=None, **kw):
    if time.time() - T0 > CUTOFF:
        print("CUTOFF reached, exiting cleanly", flush=True); sys.exit(3)
    t = time.time()
    gm, hist = lib.federated(CLIENTS, seed=seed, **FL, **kw)
    torch.save(gm.state_dict(), f"{MODELS}/{name}_s{seed}.pt")
    ce = clients_eval or CLIENTS
    pm = personalise(gm, ce, seed, ft_adv)
    rec = dict(glob=evaluate(gm, ce, keys), pers=evaluate(pm, ce, keys), hist=hist, time=time.time()-t)
    rec["summary"] = dict(glob=summ(rec["glob"]), pers=summ(rec["pers"]))
    return rec

# --------------------------------------------------------------------- blocks
def block_base():
    d = done("base"); ALL = list(ATT)
    if "naive" not in d:
        r = {}
        for n, c in CLIENTS.items():
            s = c["scale"]; X, Y = c["Xte"], c["Yte"]
            for nm, p in [("persistence", X[:, -1, 0]), ("seasonal24", X[:, 0, 0])]:
                err = (p - Y)*s
                r.setdefault(nm, {})[n] = dict(mae=float(err.abs().mean()), rmse=float((err**2).mean().sqrt()),
                                               bias=float(err.mean()), nmae=float(err.abs().mean()/(Y.mean()*s)))
        for nm in r: r[nm]["_avg"] = {k: float(np.mean([v[k] for v in r[nm].values()])) for k in ["mae", "rmse", "bias", "nmae"]}
        save("base", "naive", dict(res=r, summary={k: r[k]["_avg"]["nmae"] for k in r}))
    for seed in SEEDS:
        k = f"local_s{seed}"
        if k not in d:
            ms = {n: lib.train_single(c["Xtr"], c["Ytr"], c["Xva"], c["Yva"], c["scale"], seed=seed) for n, c in CLIENTS.items()}
            ev = evaluate(ms, CLIENTS, ALL); save("base", k, dict(res=ev, summary=summ({a: ev[a] for a in SHORT})))
        k = f"central_s{seed}"
        if k not in d:
            cat = lambda f: torch.cat([c[f] for c in CLIENTS.values()])
            m = lib.train_single(cat("Xtr"), cat("Ytr"), cat("Xva"), cat("Yva"), 1.0, seed=seed)
            ev = evaluate(m, CLIENTS, ALL); save("base", k, dict(res=ev, summary=summ({a: ev[a] for a in SHORT})))
        k = f"fedavg_s{seed}"
        if k not in d:
            rec = run_fl("fedavg", seed, ALL); rec["summary"] = {g: {a: rec["summary"][g][a] for a in SHORT} for g in rec["summary"]}
            save("base", k, rec)

def block_dp():
    d = done("dp")
    for seed in SEEDS:
        for eps in [8.0, 4.0, 2.0, 1.0]:
            k = f"dp{eps}_s{seed}"
            if k in d: continue
            rec = run_fl(f"dp{eps}", seed, SHORT, dp=DP(eps), select=False)
            rec["sigma"] = {n: lib._SIG.get((n, eps)) for n in CLIENTS}
            save("dp", k, rec)

def block_advtrain():
    d = done("advtrain")
    for seed in SEEDS:
        k = f"at_s{seed}"
        if k in d: continue
        save("advtrain", k, run_fl("at", seed, list(ATT), adv=AT, ft_adv=AT))

POISONS = {"alie": dict(kind="alie", z=0.2533), "ipm": dict(kind="ipm", eps_ipm=0.1),
           "scale_label": dict(kind="scale_label", kappa=1.0),
           "signflip": dict(kind="signflip", lam=4.0),
           "boost": dict(kind="boost", kappa=1.0, lam=5.0)}
RULES = ["fedavg", "median", "trimmed", "krum", "normclip"]

def block_poison():
    d = done("poison")
    for seed in SEEDS:
        for pn, pc in list(POISONS.items())[::-1] + [("none", None)]:
            for rule in RULES:
                k = f"{rule}_{pn}_s{seed}"
                if k in d or not claim("poison", k): continue
                mal = None if pc is None else dict(name=MAL, **pc)
                # final-round model: validation-based selection would need trusted client reports
                save("poison", k, run_fl(f"poison_{rule}_{pn}", seed, ["clean", "pgd@0.05"], clients_eval=BENIGN,
                                         rule=rule, malicious=mal, select=False))

TG_AGG = os.environ.get("TG_AGG", "trimmed")
VARIANTS = {"full": dict(dp=DP(4.0), adv=AT, rule=TG_AGG, select=False),
            "no_dp": dict(adv=AT, rule=TG_AGG, select=False),
            "no_at": dict(dp=DP(4.0), rule=TG_AGG, select=False),
            "no_robagg": dict(dp=DP(4.0), adv=AT, rule="fedavg", select=False)}

def block_proposed():
    d = done("proposed")
    plan = [("full", "none"), ("full", "boost"), ("full", "signflip"),
            ("no_dp", "none"), ("no_dp", "boost"), ("no_at", "none"), ("no_at", "boost"),
            ("no_robagg", "none"), ("no_robagg", "boost")]
    for seed in SEEDS:
        for variant, pn in plan:
            k = f"{variant}_{pn}_s{seed}"
            if k in d or not claim("proposed", k): continue
            cfg = VARIANTS[variant]
            mal = None if pn == "none" else dict(name=MAL, **POISONS[pn])
            keys = list(ATT) if (variant == "full" and pn == "none") else (SHORT if pn == "none" else ["clean", "pgd@0.05"])
            save("proposed", k, run_fl(f"prop_{variant}_{pn}", seed, keys, clients_eval=BENIGN if mal else None,
                                       ft_adv=cfg.get("adv"), malicious=mal, **cfg))

def block_aggsel():
    """Choose TriGuard-FL's aggregator on VALIDATION data (final-round benign val NMAE), seed 0, DP eps=4."""
    d = done("aggsel")
    for rule in ["median", "normclip", "cliptrim", "trimmed"]:
        for pn in ["signflip", "boost", "none"]:
            k = f"{rule}_{pn}_s0"
            if k in d or not claim("aggsel", k): continue
            mal = None if pn == "none" else dict(name=MAL, **POISONS[pn])
            t = time.time()
            if time.time() - T0 > CUTOFF: print("CUTOFF", flush=True); sys.exit(3)
            gm, hist = lib.federated(CLIENTS, seed=0, **FL, dp=DP(4.0), rule=rule, malicious=mal, select=False)
            save("aggsel", k, dict(hist=hist, val_final=hist[-1], time=time.time()-t, summary=dict(val_final=round(hist[-1], 4))))

def block_aggsel2():
    """Same selection protocol, with client momentum (beta = 0.9)."""
    d = done("aggsel")
    for rule in ["median", "cliptrim"]:
        for pn in ["signflip", "boost", "none"]:
            k = f"{rule}+mom_{pn}_s0"
            if k in d or not claim("aggsel", k): continue
            mal = None if pn == "none" else dict(name=MAL, **POISONS[pn])
            if time.time() - T0 > CUTOFF: print("CUTOFF", flush=True); sys.exit(3)
            t = time.time()
            gm, hist = lib.federated(CLIENTS, seed=0, **FL, dp=DP(4.0), rule=rule, malicious=mal, select=False, mom=0.9)
            save("aggsel", k, dict(hist=hist, val_final=hist[-1], time=time.time()-t, summary=dict(val_final=round(hist[-1], 4))))

def block_aggsel3():
    d = done("aggsel")
    for rule, mom, pn in [("krum", 0.0, "signflip"), ("krum", 0.0, "none"), ("krum", 0.0, "boost"), ("normclip", 0.9, "signflip")]:
        k = f"{rule}{'+mom' if mom else ''}_{pn}_s0"
        if k in d or not claim("aggsel", k): continue
        mal = None if pn == "none" else dict(name=MAL, **POISONS[pn])
        if time.time() - T0 > CUTOFF: print("CUTOFF", flush=True); sys.exit(3)
        t = time.time()
        gm, hist = lib.federated(CLIENTS, seed=0, **FL, dp=DP(4.0), rule=rule, malicious=mal, select=False, mom=mom)
        save("aggsel", k, dict(hist=hist, val_final=hist[-1], time=time.time()-t, summary=dict(val_final=round(hist[-1], 4))))

# ===================================================================== revision experiments
def _fl_rec(name, seed, keys, clients_eval, **kw):
    rec = run_fl(name, seed, keys, clients_eval=clients_eval, **kw)
    rec["krum_sel"] = lib.LAST_RUN.get("krum_sel"); rec["mal_idx"] = lib.LAST_RUN.get("mal_idx")
    rec["diag"] = lib.LAST_RUN.get("diag")
    return rec

def block_controls():
    """M2 controls: non-DP FedAvg at the FINAL round (same selection as DP), and clipping without noise."""
    d = done("controls")
    for seed in SEEDS:
        for nm, kw in [("fedavg_final", dict(select=False)),
                       ("cliponly", dict(dp=dict(clip=1.0, batch=256, sigma=0.0), select=False))]:
            k = f"{nm}_s{seed}"
            if k in d or not claim("controls", k): continue
            save("controls", k, _fl_rec(nm, seed, SHORT, None, **kw))

def block_dpagg(attacks=("signflip", "none")):
    """M1: robust aggregators under DP (eps=4, no adversarial training), 3 seeds, TEST data, benign sites."""
    d = done("dpagg")
    for pn in attacks:
        for seed in SEEDS:
            for rule in ["median", "trimmed", "normclip", "krum"]:
                k = f"{rule}_{pn}_s{seed}"
                if k in d or not claim("dpagg", k): continue
                mal = None if pn == "none" else dict(name=MAL, **POISONS[pn])
                save("dpagg", k, _fl_rec(f"dpagg_{rule}_{pn}", seed, ["clean", "pgd@0.05"], BENIGN,
                                         dp=DP(4.0), rule=rule, malicious=mal, select=False))

def block_dpaggboost(): block_dpagg(("boost",))

def block_dpaggipm():
    """M3b: IPM against median, trimmed mean and Krum under DP (same setting as block_dpagg)."""
    block_dpagg(("ipm",))

def block_adaptive():
    """M3: adaptive omniscient attacks (ALIE, IPM) against TriGuard-FL (Krum + DP + AT), 3 seeds."""
    d = done("adaptive")
    cfg = dict(dp=DP(4.0), adv=AT, rule="krum", select=False)
    for seed in SEEDS:
        for pn in ["ipm", "alie"]:
            k = f"triguard_{pn}_s{seed}"
            if k in d or not claim("adaptive", k): continue
            save("adaptive", k, _fl_rec(f"adapt_{pn}", seed, ["clean", "pgd@0.05"], BENIGN, ft_adv=AT,
                                        malicious=dict(name=MAL, **POISONS[pn]), **cfg))

def block_ablation2():
    """M5: TriGuard-FL without robust aggregation under sign flipping, 3 seeds."""
    d = done("proposed")
    for seed in SEEDS:
        k = f"no_robagg_signflip_s{seed}"
        if k in d or not claim("proposed", k): continue
        save("proposed", k, run_fl(f"prop_no_robagg_signflip", seed, ["clean", "pgd@0.05"], clients_eval=BENIGN,
                                   ft_adv=AT, malicious=dict(name=MAL, **POISONS["signflip"]),
                                   dp=DP(4.0), adv=AT, rule="fedavg", select=False))

def block_dpaggsf():
    """Review: extra seeds (pass seeds as argv[2]) for the DP aggregator comparison under sign flipping."""
    block_dpagg(("signflip",))

def block_adaptiveipm():
    """Review: extra seeds for IPM against TriGuard-FL."""
    d = done("adaptive")
    cfg = dict(dp=DP(4.0), adv=AT, rule="krum", select=False)
    for seed in SEEDS:
        k = f"triguard_ipm_s{seed}"
        if k in d or not claim("adaptive", k): continue
        save("adaptive", k, _fl_rec("adapt_ipm", seed, ["clean", "pgd@0.05"], BENIGN, ft_adv=AT,
                                    malicious=dict(name=MAL, **POISONS["ipm"]), **cfg))

def block_krumlog():
    """Review: rerun every Krum configuration whose selections were not logged (same seeds, same code),
    to log Krum's choice per round and to check that the reruns reproduce the published numbers."""
    d = done("krumlog")
    plan = [("poison", pn) for pn in ["none", "scale_label", "signflip", "boost"]] + [("full", "boost"), ("full", "signflip")]
    for kind, pn in plan:
        for seed in SEEDS:
            k = f"{kind}_{pn}_s{seed}"
            if k in d or not claim("krumlog", k): continue
            mal = None if pn == "none" else dict(name=MAL, **POISONS[pn])
            if kind == "poison":
                rec = _fl_rec(f"krumlog_poison_{pn}", seed, ["clean", "pgd@0.05"], BENIGN, rule="krum", malicious=mal, select=False)
            else:
                rec = _fl_rec(f"krumlog_full_{pn}", seed, ["clean", "pgd@0.05"], BENIGN, ft_adv=AT, malicious=mal,
                              dp=DP(4.0), adv=AT, rule="krum", select=False)
            save("krumlog", k, rec)

# ===================================================================== third review round (AISC #12621)
def block_noisesweep():
    """R2-2 (round 3): median under sign flipping, noise multiplier sweep at fixed clipping (C = 1, batch 256), seeds 0-2."""
    d = done("noisesweep")
    for seed in SEEDS:
        for sig in [0.0, 0.5, 1.0, 2.0, 4.0]:
            k = f"median_signflip_sig{sig}_s{seed}"
            if k in d or not claim("noisesweep", k): continue
            save("noisesweep", k, _fl_rec(f"noisesweep_{sig}", seed, ["clean", "pgd@0.05"], BENIGN,
                                          dp=dict(clip=1.0, batch=256, sigma=sig), rule="median",
                                          malicious=dict(name=MAL, **POISONS["signflip"]), select=False))

def block_dpattacker():
    """R2 Q1 (round 3): the sign-flipping client trains with the same calibrated DP-SGD (eps = 4) before flipping."""
    d = done("dpattacker")
    for seed in SEEDS:
        for rule in ["median"]:
            k = f"{rule}_signflip_dpatt_s{seed}"
            if k in d or not claim("dpattacker", k): continue
            save("dpattacker", k, _fl_rec(f"dpattacker_{rule}", seed, ["clean", "pgd@0.05"], BENIGN, dp=DP(4.0), rule=rule,
                                          malicious=dict(name=MAL, dp_attacker=True, **POISONS["signflip"]), select=False))

if __name__ == "__main__":
    {"base": block_base, "dp": block_dp, "advtrain": block_advtrain, "poison": block_poison,
     "proposed": block_proposed, "aggsel": block_aggsel, "aggsel2": block_aggsel2, "aggsel3": block_aggsel3,
     "controls": block_controls, "dpagg": block_dpagg, "dpaggboost": block_dpaggboost, "dpaggipm": block_dpaggipm,
     "adaptive": block_adaptive, "ablation2": block_ablation2,
     "dpaggsf": block_dpaggsf, "adaptiveipm": block_adaptiveipm, "krumlog": block_krumlog, "noisesweep": block_noisesweep, "dpattacker": block_dpattacker}[sys.argv[1]]()

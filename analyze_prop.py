"""TriGuard-FL ablation summary. Attack-free runs are re-averaged over the 4 benign sites so they
are comparable with the poisoning runs (which are evaluated on benign sites only)."""
import json, re, collections, numpy as np
MAL = "Caltech-SW"
d = collections.defaultdict(list)
for l in open("/home/claude/work/results/proposed.jsonl"):
    r = json.loads(l); d[re.sub(r"_s\d+$", "", r["key"])].append(r)

def avg(ev, att, q="nmae", benign=False):
    vals = []
    for e in ev:
        if benign:
            vals.append(np.mean([v[q] for n, v in e[att].items() if n not in ("_avg", MAL)]))
        else:
            vals.append(e[att]["_avg"][q])
    return np.mean(vals), np.std(vals), len(vals)

print("== all 5 sites, attack-free (personalised) ==")
for v in ["full", "no_dp", "no_at", "no_robagg"]:
    ev = [r["pers"] for r in d[f"{v}_none"]]
    print(v.ljust(10), {a: "%.3f±%.3f" % avg(ev, a)[:2] for a in ["clean", "pgd@0.05", "pgd@0.1", "fdi3@0.05", "inflate@0.1"]}, "n=%d" % len(ev))
print("\n== benign sites (Caltech-SW excluded) ==")
for v in ["full", "no_dp", "no_at", "no_robagg"]:
    for field in ["glob", "pers"]:
        row = {}
        for pn in ["none", "boost", "signflip"]:
            if f"{v}_{pn}" not in d: continue
            ev = [r[field] for r in d[f"{v}_{pn}"]]
            row[f"{pn}:clean"] = "%.3f±%.3f" % avg(ev, "clean", benign=True)[:2]
            row[f"{pn}:pgd.05"] = "%.3f" % avg(ev, "pgd@0.05", benign=True)[0]
            row[f"{pn}:bias"] = "%.2f" % avg(ev, "clean", "bias", benign=True)[0]
        print(v.ljust(10), field, row)
print("\n== TriGuard full, all attacks (personalised, 5 sites) ==")
ev = [r["pers"] for r in d["full_none"]]
for a in ev[0]:
    print(" ", a.ljust(13), "%.3f±%.3f" % avg(ev, a)[:2], " bias %.2f" % avg(ev, a, "bias")[0])

"""Publication figures. Usage: python figures.py <name>"""
import json, re, sys, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/home/claude/work/results"; OUT = "/home/claude/work/figs"
import os; os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GREY, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GREY,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False})

def save(fig, name):
    """Vector PDF/SVG for LaTeX plus 600-dpi PNG and TIFF originals for the journal (>= 500 dpi required)."""
    for ext, kw in [("pdf", {}), ("svg", {}), ("png", {"dpi": 600}), ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
        fig.savefig(f"{OUT}/{name}.{ext}", **kw)
    print("saved", name)

def load(block):
    out = collections.defaultdict(list)
    for l in open(f"{RES}/{block}.jsonl"):
        r = json.loads(l); out[re.sub(r"_s\d+$", "", r["key"])].append(r)
    return out

def stat(recs, field, att, q="nmae"):
    v = [r[field][att]["_avg"][q] for r in recs]; return np.mean(v), np.std(v)

def title(ax, t, sub=None):
    return  # journal style: findings go in the caption, not inside the figure
    ax.set_title(t, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=18 if sub else 8)
    if sub: ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=INK2)

def fig_dp():
    base = load("base")["fedavg"]; dp = load("dp")
    eps = ["inf", 8.0, 4.0, 2.0, 1.0]; labels = ["No DP", "8", "4", "2", "1"]
    series = [("clean", "No attack", GREY, "o"), ("pgd@0.05", "PGD, ρ = 0.05", BLUE, "s"), ("fdi3@0.05", "FDI on last 3 h, ρ = 0.05", ORANGE, "^")]
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    x = np.arange(len(eps))
    for att, name, col, mk in series:
        m, s = zip(*[stat(base if e == "inf" else dp[f"dp{e}"], "pers", att) for e in eps])
        ax.errorbar(x, m, yerr=s, color=col, marker=mk, ms=5, lw=2, capsize=3, label=name)
        ax.annotate(name, (x[-1], m[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    ax.set_xticks(x, labels); ax.set_xlabel("Privacy budget ε (δ = 10⁻⁵); smaller = stronger privacy")
    ax.set_ylabel("NMAE, personalised models"); ax.set_xlim(-0.3, len(eps) - 1 + 1.9); ax.set_ylim(0, 1.45)
    title(ax, "Stronger privacy costs clean accuracy but reduces attack damage",
          "Mean ± s.d. over 3 seeds, 5 sites")
    save(fig, "fig_dp")


def fig_poison():
    d = load("poison")
    rules = [("fedavg", "FedAvg"), ("median", "Median"), ("trimmed", "Trimmed mean"), ("krum", "Krum"), ("normclip", "Norm clipping")]
    atts = [("none", "No attack"), ("scale_label", "Label\nscaling"), ("signflip", "Sign\nflipping"), ("boost", "Boosted\ninflation")]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cfe0f5", "#8bb5ea", BLUE, "#1a4f91"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    vmin, vmax = 0.32, 1.0
    for ax, (field, name) in zip(axes, [("glob", "(a) Shared global model"), ("pers", "(b) Personalised models")]):
        M = np.array([[np.mean([r[field]["clean"]["_avg"]["nmae"] for r in d[f"{ru}_{a}"]]) for a, _ in atts] for ru, _ in rules])
        ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5,
                        color="white" if v > 0.75 else INK, fontweight="bold" if v > 0.45 else "normal")
        ax.set_xticks(range(len(atts)), [a for _, a in atts], fontsize=8)
        ax.set_yticks(range(len(rules)), [r for _, r in rules])
        ax.set_title(name, fontsize=9.5, color=INK, loc="left")
        ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]
        ax.tick_params(length=0)
    fig.text(0.5, -0.04, "Benign-site test NMAE (darker = worse); mean over 3 seeds", ha="center", fontsize=8.5, color=INK2)
    save(fig, "fig_poison")


def fig_framework():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.6, 3.9)); ax.set_xlim(0, 112); ax.set_ylim(-2, 54); ax.axis("off")
    def box(x, y, w, h, head, body, edge=GREY, lw=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=edge, lw=lw))
        ax.text(x + w/2, y + h - 2.6, head, ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK)
        ax.text(x + w/2, y + h/2 - 2.0, body, ha="center", va="center", fontsize=7.3, color=INK2, linespacing=1.35)
    def arrow(p, q, col=GREY):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=col, lw=1.1))
    def threat(x, y, num, text):
        ax.add_patch(plt.Circle((x, y), 1.8, color=ORANGE, zorder=5))
        ax.text(x, y, num, ha="center", va="center", fontsize=7.4, color="white", fontweight="bold", zorder=6)
        ax.text(x + 2.7, y, text, ha="left", va="center", fontsize=7.2, color=ORANGE, linespacing=1.3)
    ax.add_patch(FancyBboxPatch((1, 4), 59, 44, boxstyle="round,pad=0.4,rounding_size=1.5", fc="#f7f7f5", ec=GRID, lw=1))
    ax.text(3, 45.4, "Charging site k  (one of 5 sites)", fontsize=8.0, color=INK, fontweight="bold")
    box(2, 27, 25, 13, "Meter data", "hourly kWh +\ncalendar features\n(never leaves site)")
    box(34, 27, 24, 13, "Local training", "DP-SGD (clip + noise)\n+ PGD adversarial\ntraining", edge=BLUE, lw=1.6)
    box(34, 7, 24, 13, "Local fine-tuning", "few epochs from θ,\nearly-stopped on\nlocal validation")
    box(2, 7, 25, 13, "Deployed forecaster", "next-hour demand\nfrom the last 24 h\nof readings")
    box(80, 17, 29, 15, "Aggregation server", "Krum: keeps the update\nclosest to its\nneighbours (f = 1)", edge=BLUE, lw=1.6)
    arrow((27.8, 33.5), (33.2, 33.5)); arrow((46, 26.2), (46, 20.8)); arrow((33.2, 13.5), (27.8, 13.5))
    arrow((58.8, 35), (79.2, 29.5), col=INK2); ax.text(63, 35.6, "private update Δk", fontsize=7.4, color=INK2)
    arrow((79.2, 20), (58.8, 14), col=INK2); ax.text(64, 13.0, "global model θ", fontsize=7.4, color=INK2)
    threat(64, 44, "1", "Curious server or eavesdropper infers\nsite data from Δk  →  DP-SGD")
    threat(80, 10, "3", "Malicious site poisons its Δk\n→  robust aggregation")
    threat(4.5, 0.6, "2", "Falsified recent meter readings (FDI / adversarial)  →  adversarial training")
    save(fig, "fig_framework")


def fig_evasion():
    base = load("base"); at = load("advtrain")["at"]
    prop = load("proposed").get("full_none", []) if os.path.exists(f"{RES}/proposed.jsonl") else []
    eps = [0, 0.02, 0.05, 0.10, 0.20]
    lines = [(base["local"], "res", "Local", "#b9b8b2", "o"), (base["fedavg"], "pers", "FedAvg (pers.)", GREY, "o"),
             (at, "pers", "FedAvg + adv. training", BLUE, "s")]
    if len(prop) >= 1: lines.append((prop, "pers", "TriGuard-FL", ORANGE, "D"))
    panels = [("pgd", "nmae", "(a) PGD on the full 24-h history", "NMAE"),
              ("fdi3", "nmae", "(b) FDI on the last 3 h (budget 3ρ)", "NMAE"),
              ("inflate", "bias", "(c) Demand-inflation attack", "Mean forecast bias (kWh/h)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    for ax, (att, q, ttl, yl) in zip(axes, panels):
        for recs, field, name, col, mk in lines:
            m, sd = zip(*[stat(recs, field, "clean" if e == 0 else f"{att}@{e}", q) for e in eps])
            ax.errorbar(eps, m, yerr=sd, color=col, marker=mk, ms=3.5, lw=1.8, capsize=2, label=name)
        # naive forecasts under the SAME bounded manipulation (worst-case shift of the reading they use; FDI cannot reach
        # the 24-hour-old reading, so seasonal-naive is unaffected by it); demand-inflation panel shows bias
        nv = json.load(open(f"{RES}/naive_attack.json"))
        for key, lab, ls in [("persistence", "Persistence (same attack)", (0, (4, 2))), ("seasonal24", "Seasonal-naive (same attack)", (0, (1, 1.5)))]:
            ax.plot(eps, [nv[f"{key}|{att}|{float(e)}"][q] for e in eps], color=INK2, lw=1.1, ls=ls, label=lab, zorder=1)
        ax.set_title(ttl, fontsize=8.6, loc="left", color=INK)
        ax.set_xlabel("Attack budget ρ (fraction of site scale)", fontsize=7.6); ax.set_ylabel(yl, fontsize=7.8)
        ax.set_xticks(eps, ["0", ".02", ".05", ".10", ".20"]); ax.tick_params(labelsize=7.5)
        ax.set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.2, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13), handlelength=2.6)
    fig.tight_layout(w_pad=1.2); save(fig, "fig_evasion"); print(len(prop), "TriGuard seeds")

if __name__ == "__main__":
    globals()["fig_" + sys.argv[1]]()

# TriGuard-FL — code and results

Supplementary material for *Privacy-Preserving and Adversarially Robust Federated EV Charging Demand Forecasting*.

Everything runs on CPU (see Environment below).

```
pip install torch pandas numpy matplotlib scikit-learn
pip install --no-deps opacus
```

## 1. Data

1. Download the public ACN-Data snapshot: `git clone https://github.com/tongxin-li/ACN-Data-Static`
2. Aggregate session time series to hourly site energy:
   `python aggregate.py "ACN-Data-Static/time series data" hourly`
   (uses meter-reported cumulative energy where available, otherwise current × 208 V; writes `hourly/_validation.csv`)
3. Build the five federated clients (1 Nov 2018 – 29 Feb 2020): `python prep.py` → `data/*.csv`, `data/meta.json`

The derived hourly series are included in `data/` and `hourly/`, so steps 1–2 can be skipped.

## 2. Experiments

`python run_exp.py <block>` — every finished configuration is appended to `results/<block>.jsonl`, so runs resume.

| Block | What it runs | Paper |
|---|---|---|
| `base` | naive baselines, local, centralised, FedAvg (+ personalisation), all evasion attacks | §6.1–6.2 |
| `dp` | DP-FedAvg, ε ∈ {8, 4, 2, 1} | §6.3 |
| `advtrain` | FedAvg + PGD adversarial training | §6.2 |
| `poison` | 5 aggregation rules × {none, label scaling, sign flipping, boosted inflation} | §6.4 |
| `aggsel`, `aggsel2`, `aggsel3` | aggregator selection under DP (validation only, seed 0) | §6.5 |
| `proposed` | TriGuard-FL and ablation (`TG_AGG=krum python run_exp.py proposed`) | §6.6 |
| `controls` | non-private FedAvg at the final round; per-example clipping without noise | §6.3 |
| `dpagg` | median, trimmed mean, norm clipping, Krum under DP (ε = 4), none / sign flipping, 3 seeds, test data, with Krum-selection and update diagnostics | §6.5 |
| `ablation2` | TriGuard-FL without robust aggregation under sign flipping | §6.6 |
| `adaptive` | ALIE and IPM against TriGuard-FL, 3 seeds | §6.7 |
| `dpaggipm` | IPM against median, trimmed mean and Krum under DP | §6.7 |
| `dpaggsf` (seeds `3,4`) | two extra seeds for the DP aggregator comparison under sign flipping | §6.5, Supplementary S5 |
| `adaptiveipm` (seeds `3,4`) | two extra seeds for IPM against TriGuard-FL | §6.7, Supplementary S5 |
| `krumlog` | re-runs of every Krum configuration whose selections were not logged; checks exact reproduction | §6.4, §6.7, Supplementary S4 |

Extra seeds are passed as the second argument, e.g. `python run_exp.py dpaggsf 3,4`; `chunk2.sh block:seeds ...` runs blocks with a time cutoff.

`chunk.sh` runs blocks with a time cutoff (used because the compute environment limited job length).

## 3. Analysis and figures

- `python analyze.py base|dp|advtrain|poison` — mean ± s.d. over seeds
- `python analyze_prop.py` — TriGuard-FL ablation (benign-site re-averaging)
- `python sensitivity.py fedavg dp8.0 dp4.0 dp2.0 dp1.0 at` — input-gradient sensitivity (needs saved models)
- `python figures.py framework|evasion|dp|poison` — figures in `figs/`
- `python masking.py <seed>` — gradient-masking diagnostics (PGD-100 with restarts, transfer, SPSA) → `results/masking_<seed>.json`, `masking_summary.json` (§6.3)
- `python diagref.py` — update-coherence reference without DP → `results/diagref.json` (§6.5)
- `python check_excluded.py` — unusable session files per garage (Supplementary Table S1; needs the raw snapshot)
- `python validate_meter.py` — current × 208 V vs meter energy with bootstrap intervals → `results/meter_validation.json` (Supplementary Tables S2–S3)
- `python dp_accounting.py` — per-client q, T, σ and achieved ε → `results/dp_accounting.json` (Supplementary Table S4)

## Environment

`requirements_frozen.txt` lists every installed package of the environment the results were produced in (Python 3.13.16, PyTorch 2.14.1 CPU, Opacus 1.6.0, NumPy 2.5.3, pandas 3.0.5). Runs are seeded and single-threaded (`NT=1`), and re-running a configuration reproduces its stored results exactly.

## Files

- `lib.py` — data windows, GRU forecaster, federated training, robust aggregators, DP-SGD (per-example gradients via `torch.func`), RDP calibration, evasion attacks, poisoning.
- `results/` — raw JSON-lines results for every configuration and seed.
- `figs/` — publication figures (PNG, PDF and SVG).

## Third review round (AISC-12621)

| Command | Purpose | Results | Article / supplementary |
|---|---|---|---|
| `python run_exp.py noisesweep 0,1,2` | Median under sign flipping, noise multiplier sigma in {0, 0.5, 1, 2, 4} at fixed clipping (C = 1, batch 256) | `results/noisesweep.jsonl`, `results/noisesweep_summary.json` | Section 6.5, Table S16 |
| `python run_exp.py dpattacker 0,1,2` | Sign-flipping attacker that also trains with calibrated DP-SGD (eps = 4) | `results/dpattacker.jsonl` | Section 6.5, Table S25 |
| `python tune.py <candidate>+ft+bs256` | Federated-budget candidates repeated at batch size 256 | `logs/tune256.log` | Section 5.1, Table S5 |
| `python rev3/naive_attack.py` | Persistence and seasonal-naive forecasts under the same bounded manipulation | `results/naive_attack.json` | Figure 2, Table S24 |
| `python figures.py evasion|dp|poison|framework` | All figures (PDF, SVG, 600-dpi PNG and TIFF) | `figs/` | Figures 1-4 |

`lib.py` logs per-round diagnostics, including the aggregate's projection on the honest mean and on the attacker's update
(`diag.proj_honest`, `diag.proj_mal`). Runs are seeded and single-threaded; re-running the 11 noise-sweep configurations of
the second round in a fresh environment (Python 3.13, PyTorch 2.14.1, Opacus 1.6.0) reproduced their stored values exactly.

"""Report figures from SAVED results and reports only (nothing is trained or re-scored with new settings).
Each figure prints a check line comparing what it plots with the number already in the reports.
Writes PNGs to reports/figures/. Run with the base Anaconda Python (matplotlib):
  /opt/anaconda3/bin/python -B analysis/make_figures.py .
Figures
  1 loss curves: tuning-slice (validation) pinball loss per epoch, masked CNN, 4 folds x 3 seeds, best epoch marked
  2 error per test car, by model (Phase 1 comparison; XGBoost = 5,000-round re-run)
  3 error by speed regime (stop-go)
  4 coverage of the 90% range per car: raw, pooled calibration, per-car first-drive calibration (H2)
  5 alerts per hour vs on-delay on calibration cars (why 45 s)
  6 fault-size sweep: share caught vs size
  7 catch rate at equal alert rates, CNN vs XGBoost (post-hoc)
  8 pause monitoring while stopped: alerts vs faults caught (post-hoc)
"""
import json, os, re, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
N = sys.argv[1]; R = f"{N}/results"; OUT = f"{N}/reports/figures"; os.makedirs(OUT, exist_ok=True)
TG = {"eLoad": "Engine load (% points)", "tPos": "Throttle (% points)", "maf": "Airflow (g/s)"}
SHORT = {"eLoad": "Engine load", "tPos": "Throttle", "maf": "Airflow"}
MODELS = {"Masked CNN": ("results", "mcnn", [0, 1, 2]), "Masked GRU": ("results", "mgru", [0, 1, 2]),
          "XGBoost": ("results_xgb5000", "xgb", [0]), "Linear quantile": ("results", "linq", [0, 1, 2]),
          "Ridge": ("results", "ridge", [0, 1, 2])}
COL = {"Masked CNN": "#08519c", "Masked GRU": "#6baed6", "XGBoost": "#e6550d", "Linear quantile": "#31a354", "Ridge": "#969696"}
BINS = [(-1, 0.5, "stopped"), (0.5, 10, "crawl"), (10, 40, "moderate"), (40, 999, "higher")]   # as analysis/alert_detail.py
rep1 = open(f"{N}/reports/phase1_results.txt").read()
def cq(s): n = len(s); return np.quantile(s, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
def save(fig, name): fig.tight_layout(); fig.savefig(f"{OUT}/{name}", dpi=150); plt.close(fig); print("  wrote", name)

# ---------- 1 loss curves
fig, axs = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
for k, ax in enumerate(axs):
    for s in (0, 1, 2):
        j = json.load(open(f"{R}/fold{k}/mcnn_eLoad_W30_s{s}.json")); h = j["tune_loss_history"]
        ax.plot(range(1, len(h) + 1), h, lw=1, label=f"seed {s}"); ax.plot(j["best_epoch"], h[j["best_epoch"] - 1], "o", color="k", ms=4)
    ax.set_title(f"fold {k}"); ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
axs[0].set_ylabel("tuning-slice pinball loss"); axs[0].legend(fontsize=8)
fig.suptitle("Masked CNN: validation (tuning-slice) loss; dot = best epoch kept; training stops 3 epochs without improvement", fontsize=10)
save(fig, "fig1_loss_curves.png")

# ---------- 2 + 3 error per car and by speed regime
mae, reg = {}, {}
for tg in TG:
    for m, (root, name, seeds) in MODELS.items():
        per, per_r = {}, {}
        for k in range(4):
            for s in seeds:
                d = np.load(f"{N}/{root}/fold{k}/{name}_{tg}_W30_s{s}.npz")
                e = np.abs(d["test_y"] - d["test_p"][:, 1 if d["test_p"].shape[1] == 3 else 0]); c = d["test_car"]; sp = d["test_speed"]
                for cc in np.unique(c):
                    per.setdefault(int(cc), []).append(e[c == cc].mean())
                    for a, b, nm in BINS:
                        sel = (c == cc) & (sp > a) & (sp <= b)
                        if sel.any(): per_r.setdefault((nm, int(cc)), []).append(e[sel].mean())
        mae[(tg, m)] = {cc: np.mean(v) for cc, v in per.items()}
        reg[(tg, m)] = {nm: np.mean([np.mean(v) for (n2, cc), v in per_r.items() if n2 == nm]) for a, b, nm in BINS}
print("Check 2 (mean over cars; Phase 1: load CNN 13.725, GRU 14.278, linQ 16.729, ridge 16.947; XGBoost 5,000 rounds 14.87):")
for tg in TG: print(f"  {SHORT[tg]:11} " + "  ".join(f"{m}: {np.mean(list(mae[(tg, m)].values())):.3f}" for m in MODELS))
fig, axs = plt.subplots(3, 1, figsize=(11, 9))
for ax, tg in zip(axs, TG):
    cars = sorted(mae[(tg, "Masked CNN")]); x = np.arange(len(cars))
    for i, m in enumerate(MODELS):
        ax.plot(x + (i - 2) * 0.12, [mae[(tg, m)][c] for c in cars], "o", color=COL[m], label=m, ms=5)
    ax.set_xticks(x); ax.set_xticklabels([f"car {c}" for c in cars]); ax.set_ylabel(f"MAE, {TG[tg]}"); ax.grid(alpha=0.3)
axs[0].legend(ncol=5, fontsize=8); axs[0].set_title("Prediction error on unseen test cars (each car scored once, as a test car)")
save(fig, "fig2_error_per_car.png")
print("Check 3 (Phase 1, load CNN by regime: stopped 11.79, crawl 13.73, moderate 13.22, higher 14.97):")
print("  " + "  ".join(f"{nm}: {reg[('eLoad', 'Masked CNN')][nm]:.2f}" for a, b, nm in BINS))
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, tg in zip(axs, TG):
    x = np.arange(4); ms = ["Masked CNN", "XGBoost", "Linear quantile", "Ridge"]
    for i, m in enumerate(ms):
        ax.bar(x + (i - 1.5) * 0.2, [reg[(tg, m)][nm] for a, b, nm in BINS], 0.2, color=COL[m], label=m)
    ax.set_xticks(x); ax.set_xticklabels([nm for a, b, nm in BINS]); ax.set_title(SHORT[tg]); ax.set_ylabel(f"MAE, {TG[tg]}"); ax.grid(alpha=0.3, axis="y")
axs[0].legend(fontsize=8); fig.suptitle("Error by speed (stopped 0, crawl 0-10, moderate 10-40, higher 40+ km/h); mean over test cars", fontsize=10)
save(fig, "fig3_error_by_speed.png")

# ---------- 4 coverage per car
LAB = {"eLoad": "Load", "tPos": "Throttle", "maf": "Airflow"}
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
print("Check 4 (pooled coverage per car here vs phase1_results.txt, masked CNN):")
for ax, tg in zip(axs, TG):
    raw, pool = {}, {}
    for k in range(4):
        for s in (0, 1, 2):
            d = np.load(f"{R}/fold{k}/mcnn_{tg}_W30_s{s}.npz"); q = cq(np.maximum(d["cal_p"][:, 0] - d["cal_y"], d["cal_y"] - d["cal_p"][:, 2]))
            y, P, c = d["test_y"], d["test_p"], d["test_car"]
            for cc in np.unique(c):
                r = c == cc
                raw.setdefault(int(cc), []).append(np.mean((y[r] >= P[r, 0]) & (y[r] <= P[r, 2])))
                pool.setdefault(int(cc), []).append(np.mean((y[r] >= P[r, 0] - q) & (y[r] <= P[r, 2] + q)))
    blk = rep1.split(f"\n== {LAB[tg]} (")[1].split("\n==")[0]
    pc = {int(a): float(b) for a, _, b in re.findall(r"(\d+):([\d.]+)->([\d.]+)", blk.split("per car (pooled -> per-car coverage):")[1].split("\n")[0])}
    rp = {int(a): float(a2) for a, a2, _ in re.findall(r"(\d+):([\d.]+)->([\d.]+)", blk.split("per car (pooled -> per-car coverage):")[1].split("\n")[0])}
    cars = sorted(raw); x = np.arange(len(cars))
    print(f"  {SHORT[tg]:11} largest gap {max(abs(np.mean(pool[c]) - rp[c]) for c in cars):.3f} (report rounds to 0.01)")
    ax.axhspan(0.85, 0.95, color="#e5f5e0"); ax.axhline(0.9, color="k", lw=0.8)
    ax.plot(x, [np.mean(raw[c]) for c in cars], "x", color="#969696", label="raw model range")
    ax.plot(x, [np.mean(pool[c]) for c in cars], "o", color="#6baed6", label="calibrated on other cars (pre-registered)")
    ax.plot(x, [pc[c] for c in cars], "o", color="#08519c", label="per-car first-drive calibration (post-hoc)")
    ax.set_xticks(x); ax.set_xticklabels(cars); ax.set_xlabel("test car"); ax.set_title(SHORT[tg]); ax.grid(alpha=0.3)
axs[0].set_ylabel("share of seconds inside the 90% range"); axs[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Range coverage per unseen car (green band = 85-95%), masked CNN, mean of 3 seeds", fontsize=10)
save(fig, "fig4_coverage_per_car.png")

# ---------- 5 alerts vs on-delay
rows = re.findall(r"P=\s*(\d+)s\s+median car\s+([\d.]+)\s+mean\s+([\d.]+)\s+worst\s+([\d.]+)", rep1)
Ps = [int(r[0]) for r in rows]; med = [float(r[1]) for r in rows]; worst = [float(r[3]) for r in rows]
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.semilogy(Ps, [max(v, 1e-3) for v in med], "o-", color="#08519c", label="median calibration car")
ax.semilogy(Ps, worst, "s--", color="#de2d26", label="worst calibration car")
ax.axhline(0.1, color="k", lw=0.8); ax.text(Ps[0], 0.12, "budget 0.1 per hour", fontsize=8); ax.axvline(45, color="#31a354", lw=1)
ax.set_xlabel("on-delay P (s): reading outside its range this long before an alert"); ax.set_ylabel("alerts per driving hour (log scale; 0 is drawn at 0.001)")
ax.set_title("Alert rule chosen on calibration cars: shortest P meeting the budget = 45 s"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
save(fig, "fig5_alerts_vs_ondelay.png"); print(f"Check 5: P=45 median {med[Ps.index(45)]} (Phase 1: 0.073)")

# ---------- 6 fault-size sweep
sw = open(f"{N}/reports/phase2_fault_sweep.txt").read()
fig, axs = plt.subplots(2, 3, figsize=(15, 6.5), sharey=True)
for j, tg in enumerate(TG):
    blk = sw.split(f"===== {SHORT[tg]}")[1].split("=====")[0]
    for i, dirn in enumerate(("reads too low", "reads too high")):
        part = blk.split(dirn)[1].split("reads too")[0]; ax = axs[i, j]
        for m in ("masked CNN", "masked GRU", "XGBoost", "linear quantile"):
            v = re.search(rf"{m}\s+\|((?:\s+\d+%){{10}})", part)
            ax.plot(range(10, 101, 10), [int(x) for x in re.findall(r"(\d+)%", v.group(1))], "o-", ms=3, label=m,
                    color=COL[{"masked CNN": "Masked CNN", "masked GRU": "Masked GRU", "XGBoost": "XGBoost", "linear quantile": "Linear quantile"}[m]])
        ax.axhline(50, color="k", lw=0.6, ls=":"); ax.set_title(f"{SHORT[tg]}: {dirn}"); ax.grid(alpha=0.3)
        if i == 1: ax.set_xlabel("fault size (% of the reading)")
for ax in axs[:, 0]: ax.set_ylabel("faults caught (%)")
axs[0, 0].legend(fontsize=8); fig.suptitle("Fault-size sweep: 120 s faults on test cars, 45 s rule (secondary analysis)", fontsize=10)
save(fig, "fig6_fault_size_sweep.png")

# ---------- 7 equal alert rates
ph = open(f"{N}/reports/phase2_posthoc_cnn_xgb.txt").read().split("(b)")[1]
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
for ax, tg in zip(axs, TG):
    lines = re.findall(r"(CNN's rule rate [\d.]+/h|[\d.]+/h)\s*: CNN\s+([\d.]+)%\s+XGBoost\s+([\d.]+)%", "\n".join(ph.split(f"  {SHORT[tg]} (")[1].split("partial")[0].split("\n")[:4]))
    x = np.arange(len(lines))
    ax.bar(x - 0.2, [float(l[1]) for l in lines], 0.4, color=COL["Masked CNN"], label="Masked CNN")
    ax.bar(x + 0.2, [float(l[2]) for l in lines], 0.4, color=COL["XGBoost"], label="XGBoost")
    ax.set_xticks(x); ax.set_xticklabels([l[0].replace("CNN's rule rate", "CNN rule\n") for l in lines], fontsize=8)
    ax.set_title(SHORT[tg]); ax.grid(alpha=0.3, axis="y")
axs[0].set_ylabel("faults caught (%)"); axs[0].legend(fontsize=8)
fig.suptitle("Post-hoc: faults caught when both models raise the same alerts per hour (official fault set)", fontsize=10)
save(fig, "fig7_equal_alert_rate.png")

# ---------- 8 pause while stopped
sg = open(f"{N}/reports/stopgo_gate.txt").read()
al = {r: (float(a), float(b)) for r, a, b in re.findall(r"^\s+(always|moving only)\s*: median ([\d.]+)/h, mean ([\d.]+)", sg, re.M)}
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 2.2]})
axs[0].bar([0, 1], [al["always"][1], al["moving only"][1]], color=["#969696", "#08519c"])
axs[0].set_xticks([0, 1]); axs[0].set_xticklabels(["always monitor", "pause while stopped"]); axs[0].set_ylabel("mean alerts per driving hour"); axs[0].grid(alpha=0.3, axis="y")
for i, r in enumerate(("always", "moving only")): axs[0].text(i, al[r][1], f"median car {al[r][0]}", ha="center", va="bottom", fontsize=8)
labels, a1, a2 = [], [], []
for tg in TG:
    blk = sg.split(f"===== {SHORT[tg]}")[1].split("=====")[0]
    for f in ("bias +1 SD", "bias -1 SD", "drift +2 SD", "drift -2 SD"):
        v = re.search(rf"{re.escape(f)}\s+always\s+([\d.]+)%\s+moving only\s+([\d.]+)%", blk)
        labels.append(f"{SHORT[tg][:5]}. {f}"); a1.append(float(v.group(1))); a2.append(float(v.group(2)))
x = np.arange(len(labels))
axs[1].bar(x - 0.2, a1, 0.4, color="#969696", label="always monitor"); axs[1].bar(x + 0.2, a2, 0.4, color="#08519c", label="pause while stopped")
axs[1].set_xticks(x); axs[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=7); axs[1].set_ylabel("faults caught (%)"); axs[1].legend(fontsize=8); axs[1].grid(alpha=0.3, axis="y")
fig.suptitle("Post-hoc: pausing the check while stopped (9% of driving) halves alerts; cost in faults caught", fontsize=10)
save(fig, "fig8_pause_while_stopped.png")
print("Check 8:", al)

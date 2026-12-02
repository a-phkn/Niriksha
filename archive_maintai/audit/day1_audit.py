"""MaintAI Day 1 data audit (read-only on data/).

Answers the Day 1 gate questions on the UCI hydraulic dataset, plus two side
checks: correlation between nearby cycles (to choose the purge gap) and EPS1
motor power by condition grade (to decide the optional energy-cost term).

Usage (from the MaintAI folder):
    python3 audit/day1_audit.py            # data in ./data, provisional gap 5
    python3 audit/day1_audit.py data --gap 8

Creates:
    reports/day1_audit.txt          everything printed below
    reports/provisional_pools.json  trial and candidate splits (cycle indices), NOT frozen
Needs only numpy.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

PHYSICAL = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1",
            "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]
COLS = {"PS": 6000, "EPS1": 6000, "FS": 600, "TS": 60, "VS1": 60}  # samples per 60 s cycle
TARGETS = ["cooler", "valve", "pump", "accumulator"]               # profile.txt columns 1-4
POOLS = ("train", "dev", "test")
SPLIT = (0.6, 0.2, 0.2)
N_CYCLES = 2205

lines_out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines_out.append(s)

def expected_cols(name):
    return next(v for k, v in COLS.items() if name.startswith(k))

def scan_file(path):
    """Stream one sensor file: return (rows, set of column counts, per-row means)."""
    widths, means = set(), []
    with open(path) as f:
        for line in f:
            vals = np.array(line.split(), dtype=float)
            widths.add(vals.size)
            means.append(vals.mean())
    return len(means), widths, np.array(means)

def runs_of(cond):
    """Runs of consecutive cycles with identical 4-part condition. Returns [start, end) pairs."""
    runs, s = [], 0
    for i in range(1, len(cond) + 1):
        if i == len(cond) or not np.array_equal(cond[i], cond[s]):
            runs.append((s, i)); s = i
    return runs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", nargs="?", default="data")
    ap.add_argument("--gap", type=int, default=5, help="provisional purge gap (cycles)")
    a = ap.parse_args()
    root = Path(a.data_dir)
    if not (root / "profile.txt").exists():
        sys.exit(f"profile.txt not found in {root}")

    # A. Files
    say("== A. Physical sensor files ==")
    means, all_ok = {}, True
    for name in PHYSICAL:
        p = root / f"{name}.txt"
        if not p.exists():
            say(f"{name:5s} MISSING"); all_ok = False; continue
        rows, widths, m = scan_file(p)
        good = rows == N_CYCLES and widths == {expected_cols(name)}
        all_ok &= good
        means[name] = m
        say(f"{name:5s} rows {rows}, columns {sorted(widths)}  "
            f"{'ok' if good else 'UNEXPECTED (expected %d x %d)' % (N_CYCLES, expected_cols(name))}")
    say(f"All 14 physical files present with documented shape: {all_ok}")

    prof = np.loadtxt(root / "profile.txt").astype(int)
    cond, flag = prof[:, :4], prof[:, 4]
    stable = flag == 0                       # UCI: 0 = conditions stable

    # B. Stable cycles
    say("\n== B. Stable cycles ==")
    say(f"profile.txt rows: {len(prof)}")
    say(f"Stable (flag 0): {stable.sum()}   possibly not stable (flag 1): {(~stable).sum()}   "
        f"plan expects 1449 / 756")

    # C. Combinations
    say("\n== C. Condition grades and combinations (stable cycles) ==")
    for j, t in enumerate(TARGETS):
        v, c = np.unique(cond[stable, j], return_counts=True)
        say(f"{t:12s} " + ", ".join(f"{x}: {n}" for x, n in zip(v, c)))
    combos, cc = np.unique(cond[stable], axis=0, return_counts=True)
    say(f"Distinct 4-part combinations: {len(combos)}; cycles per combination "
        f"min {cc.min()}, median {int(np.median(cc))}, max {cc.max()}")

    # D. Runs and trial split
    say("\n== D. Condition runs and trial three-pool split ==")
    runs = runs_of(cond)
    ln = np.array([e - s for s, e in runs])
    sl = np.array([stable[s:e].sum() for s, e in runs])
    say(f"Runs (all cycles): {len(runs)}; length min {ln.min()}, median {int(np.median(ln))}, max {ln.max()}")
    say(f"Stable cycles per run: min {sl.min()}, median {int(np.median(sl))}, max {sl.max()}")
    g = a.gap
    pools = {p: [] for p in POOLS}
    skipped = 0
    for s, e in runs:
        idx = [i for i in range(s, e) if stable[i]]
        usable = len(idx) - 2 * g
        n_tr = int(round(usable * SPLIT[0])) if usable > 0 else 0
        n_dv = int(round(usable * SPLIT[1])) if usable > 0 else 0
        n_te = usable - n_tr - n_dv
        if min(n_tr, n_dv, n_te) < 1:
            skipped += 1; continue
        pools["train"] += idx[:n_tr]
        pools["dev"] += idx[n_tr + g:n_tr + g + n_dv]
        pools["test"] += idx[n_tr + 2 * g + n_dv:n_tr + 2 * g + n_dv + n_te]
    say(f"Trial: split {SPLIT}, gap {g} stable cycles between blocks; "
        f"runs too short to split: {skipped} of {len(runs)}")
    say("Pool sizes: " + ", ".join(f"{p} {len(v)}" for p, v in pools.items()))
    say("Cycles per grade per pool:")
    gate = True
    for j, t in enumerate(TARGETS):
        for v in np.unique(cond[stable, j]):
            row = [int((cond[pools[p], j] == v).sum()) for p in POOLS]
            gate &= min(row) > 0
            say(f"  {t:12s} {v:>4}: train {row[0]:4d}  dev {row[1]:4d}  test {row[2]:4d}"
                + ("   <-- MISSING" if min(row) == 0 else ""))
    say(f"Every grade present in every pool: {gate}")

    # E. Nearby-cycle correlation
    say("\n== E. Correlation between nearby stable cycles, within runs ==")
    say("Per-cycle sensor mean minus its run mean, correlated with the value k cycles later.")
    run_idx = [[i for i in range(s, e) if stable[i]] for s, e in runs]
    for name in ("PS1", "FS1", "TS1", "EPS1"):
        if name not in means: continue
        m = means[name]
        resid = np.full(N_CYCLES, np.nan)
        for idx in run_idx:
            if idx: resid[idx] = m[idx] - m[idx].mean()
        rs = []
        for k in range(1, 31):
            x = [resid[i] for idx in run_idx for i in idx[:-k]] if k else []
            y = [resid[i] for idx in run_idx for i in idx[k:]]
            rs.append(np.corrcoef(x, y)[0, 1] if len(x) > 10 else float("nan"))
        first = next((k for k, r in enumerate(rs, 1) if abs(r) < 0.1), None)
        say(f"{name:5s} r at k=1,2,5,10,20,30: "
            + ", ".join(f"{rs[k - 1]:+.2f}" for k in (1, 2, 5, 10, 20, 30))
            + f"   first k with |r| < 0.1: {first}")
    say("The 0.1 cut-off is a reading aid, not a rule; choose the gap from these values and record why.")

    # F. EPS1 by grade
    say("\n== F. EPS1 mean motor power by grade (stable cycles) ==")
    ETA_CUT = 0.05      # reading aid, not a statistical rule
    TARIFF = 6.60       # Rs/kWh, HT-2(a) as reported; unconfirmed against the KERC order
    p = means["EPS1"]
    eta, spreads = {}, {}
    for j, t in enumerate(TARGETS):
        groups, parts = [], []
        for v in np.unique(cond[stable, j]):
            x = p[stable & (cond[:, j] == v)]
            groups.append(x); parts.append(f"{v}: {x.mean():.0f} W")
        allx = np.concatenate(groups)
        eta[t] = sum(len(x) * (x.mean() - allx.mean()) ** 2 for x in groups) / ((allx - allx.mean()) ** 2).sum()
        spreads[t] = max(x.mean() for x in groups) - min(x.mean() for x in groups)
        say(f"{t:12s} " + "; ".join(parts) + f"   variance explained by grade: {eta[t]:.2f}")
    varying = [t for t in TARGETS if eta[t] >= ETA_CUT]
    if varying:
        say(f"Motor power varies with grade for: {', '.join(varying)} (variance explained >= {ETA_CUT}, a reading aid). "
            "By the plan's rule (keep the term only if power differs across grades), the energy term stays.")
    else:
        say(f"Motor power explains less than {ETA_CUT} of variance for every part. "
            "By the plan's rule, the energy term is dropped.")
    to_rs = lambda watts: watts * 60 / 3.6e6 * TARIFF
    big = max(spreads, key=spreads.get)
    say(f"Scale: mean {p[stable].mean():.0f} W over 60 s = Rs {to_rs(p[stable].mean()):.2f} per cycle at Rs {TARIFF}/kWh (tariff unconfirmed). "
        f"Largest gap between grades: {spreads[big]:.0f} W ({big}) = Rs {to_rs(spreads[big]):.3f} per cycle.")
    say("For comparison, the plan's illustrative downtime cost is about Rs 25,500 per factory-hour. "
        "Whether a term this size is worth keeping is a team decision, recorded with these numbers.")

    # G. TS1 drift across run boundaries
    say("\n== G. Drift across run boundaries, in chronological cycle order ==")
    say("Each stable cycle's sensor mean minus the mean of its 4-part condition combination,")
    say("correlated with the cycle k positions later in the original sequence (stable pairs only).")
    run_id = np.empty(N_CYCLES, int)
    for r, (s, e) in enumerate(runs):
        run_id[s:e] = r
    _, combo_id = np.unique(cond, axis=0, return_inverse=True)
    combo_id = combo_id.ravel()
    for name in ("TS1", "PS1"):
        m = means[name]
        resid = np.full(N_CYCLES, np.nan)
        for c in np.unique(combo_id[stable]):
            sel = stable & (combo_id == c)
            resid[sel] = m[sel] - m[sel].mean()
        say(f"{name}:")
        for k in (1, 2, 3, 5, 10, 20, 30):
            i = np.arange(N_CYCLES - k); jj = i + k
            ok = stable[i] & stable[jj]
            cross = ok & (run_id[i] != run_id[jj])
            r_all = np.corrcoef(resid[i[ok]], resid[jj[ok]])[0, 1]
            r_x = np.corrcoef(resid[i[cross]], resid[jj[cross]])[0, 1] if cross.sum() > 10 else float("nan")
            say(f"  k={k:2d}: all pairs r {r_all:+.2f} (n {ok.sum()}); pairs crossing a run boundary r {r_x:+.2f} (n {cross.sum()})")
    say("Read this before choosing how many edge cycles to drop; dropping edges may not remove drift leakage.")

    # H. Whole-run split candidates
    say("\n== H. Whole-run split candidates (validation only; nothing is chosen or frozen) ==")
    MIN_PER_GRADE = 30   # adequacy threshold fixed before this run; a heuristic, not a statistical rule
    say(f"Rules fixed before running: each run goes to exactly one pool; runs are taken in a set order and")
    say(f"assigned to train until 60% of stable cycles, dev until 80%, test after. Two orders only:")
    say(f"  contiguous = chronological; shuffled = one permutation with seed 0 (no other seeds tried).")
    say(f"Edge cycles dropped at each run's start and end: 0, 2, 5 (all reported). Adequate = >= {MIN_PER_GRADE} cycles per grade per pool.")
    say("No model is fitted in this audit; the test pool is only defined here, and its fingerprint is printed.")
    live = [r for r in range(len(runs)) if stable[runs[r][0]:runs[r][1]].any()]
    weight = {r: int(stable[runs[r][0]:runs[r][1]].sum()) for r in live}
    total = sum(weight.values())
    orders = {"contiguous": live, "shuffled": list(np.random.default_rng(0).permutation(live))}
    candidates = {}
    for oname, order in orders.items():
        pool_of, cum = {}, 0
        for r in order:
            pool_of[r] = "train" if cum < 0.6 * total else ("dev" if cum < 0.8 * total else "test")
            cum += weight[r]
        runsets = {pl: {r for r in pool_of if pool_of[r] == pl} for pl in POOLS}
        disjoint = all(not (runsets[x] & runsets[y]) for x in POOLS for y in POOLS if x < y)
        candidates[oname] = {}
        for edge in (0, 2, 5):
            cyc = {pl: [] for pl in POOLS}
            for r, pl in pool_of.items():
                s, e = runs[r]
                cyc[pl] += [i for i in range(s + edge, e - edge) if stable[i]]
            counts = {(t, v): [int((cond[cyc[pl], j] == v).sum()) for pl in POOLS]
                      for j, t in enumerate(TARGETS) for v in np.unique(cond[stable, j])}
            worst = min(counts, key=lambda key: min(counts[key]))
            ok = min(counts[worst]) >= MIN_PER_GRADE and disjoint
            combos = {pl: {tuple(cond[i]) for i in cyc[pl]} for pl in POOLS}
            fp = hashlib.sha256(",".join(map(str, sorted(cyc["test"]))).encode()).hexdigest()[:12]
            say(f"\n[{oname}, edge {edge}] runs train/dev/test {len(runsets['train'])}/{len(runsets['dev'])}/{len(runsets['test'])}; "
                f"runs in more than one pool: {'none' if disjoint else 'YES'}")
            say(f"  usable cycles {len(cyc['train'])}/{len(cyc['dev'])}/{len(cyc['test'])}; "
                f"distinct combinations {len(combos['train'])}/{len(combos['dev'])}/{len(combos['test'])}; "
                f"shared combinations train-dev {len(combos['train'] & combos['dev'])}, "
                f"train-test {len(combos['train'] & combos['test'])}, dev-test {len(combos['dev'] & combos['test'])}")
            if edge == 0:
                for (t, v), row in counts.items():
                    flag = "   <-- MISSING" if min(row) == 0 else ("   <-- below threshold" if min(row) < MIN_PER_GRADE else "")
                    say(f"    {t:12s} {v:>4}: train {row[0]:4d}  dev {row[1]:4d}  test {row[2]:4d}{flag}")
            say(f"  smallest grade count: {min(counts[worst])} ({worst[0]} {worst[1]}); test fingerprint {fp}; "
                f"meets the fixed criteria: {'YES' if ok else 'NO'}")
            candidates[oname][f"edge{edge}"] = {"meets_criteria": bool(ok), "test_sha256_12": fp,
                                               **{pl: [int(i) for i in cyc[pl]] for pl in POOLS}}

    # I. Definitions and reconciliation
    say("\n== I. Definitions and count reconciliation ==")
    say("Run = maximal sequence of consecutive cycles (in file order, all 2,205) with the same 4 condition labels.")
    say("Stable flag is NOT part of the run definition. Splits use only runs with at least one stable cycle.")
    n_live = len(live)
    say(f"Runs: {len(runs)} total = {n_live} with >= 1 stable cycle + {len(runs) - n_live} with none.")
    live_combo = [tuple(cond[runs[r][0]]) for r in live]
    repeats = len(live_combo) - len(set(live_combo))
    say(f"Distinct combinations among the {n_live} usable runs: {len(set(live_combo))}; "
        f"combinations appearing in more than one usable run: {repeats}.")
    first_unstable = sum(1 for r in live if not stable[runs[r][0]])
    say(f"Usable runs whose first cycle is flagged not stable: {first_unstable} of {n_live} "
        "(if 0, the stable flag does not screen out the first cycle after a condition change).")
    say("Edge rule: drop cycles within `edge` positions of a run's first or last cycle (positions count all cycles), keep the stable rest.")
    for edge in (0, 2, 5):
        by_len = {}
        for r in live:
            s, e = runs[r]
            L = weight[r]
            kept = sum(1 for i in range(s + edge, e - edge) if stable[i])
            by_len.setdefault((e - s, L), []).append(kept)
        parts = [f"length {tl} with {L} stable: {len(v)} runs keep {sorted(set(v))}" for (tl, L), v in sorted(by_len.items())]
        say(f"  edge {edge}: total kept {sum(sum(v) for v in by_len.values())}; " + "; ".join(parts))

    # J. TS1 settling curve by position within run
    say("\n== J. TS1 by position within a run (stable cycles, minus combination mean) ==")
    say("Question: is the alternating correlation in G a shared within-run shape? If so, the mean below changes")
    say("systematically with position and position explains a large share of the variance.")
    ts = means["TS1"]
    resid_c = np.full(N_CYCLES, np.nan)
    for c in np.unique(combo_id[stable]):
        sel = stable & (combo_id == c)
        resid_c[sel] = ts[sel] - ts[sel].mean()
    pos = np.full(N_CYCLES, -1)
    for r in live:
        s, e = runs[r]
        idx = [i for i in range(s, e) if stable[i]]
        pos[idx] = np.arange(len(idx))
    for k in range(pos.max() + 1):
        v = resid_c[pos == k]
        say(f"  position {k + 1:2d}: mean {v.mean():+.3f} C, sd {v.std():.3f}, runs {v.size}")
    v_all = resid_c[stable]
    ss_pos = sum((pos == k).sum() * resid_c[pos == k].mean() ** 2 for k in range(pos.max() + 1))
    say(f"  share of TS1 residual variance explained by position: {ss_pos / ((v_all - v_all.mean()) ** 2).sum():.2f}")

    # K. Boundaries: continuity and carry-over
    say("\n== K. Run boundaries: temperature continuity and carry-over ==")
    raw = np.loadtxt(root / "TS1.txt")
    bounds = [runs[r][0] for r in live if runs[r][0] > 0]          # b = first cycle of a usable run
    cooler_change = sum(1 for b in bounds if cond[b - 1, 0] != cond[b, 0])
    say(f"Boundaries into usable runs: {len(bounds)}; of these the cooler grade changes at {cooler_change}.")
    say("  (If this is small, 'predict the previous cooler grade' cannot test carry-over: the answer is usually the current grade.)")
    within = [i for i in range(1, N_CYCLES) if run_id[i] == run_id[i - 1]]
    d_b = np.abs(raw[bounds, 0] - raw[np.array(bounds) - 1, -1])
    d_w = np.abs(raw[within, 0] - raw[np.array(within) - 1, -1])
    say(f"Jump from last TS1 sample of one cycle to first sample of the next: median {np.median(d_b):.3f} C across boundaries, "
        f"{np.median(d_w):.3f} C within runs.")
    rp = np.random.default_rng(2).integers(0, N_CYCLES, (len(within), 2))
    d_r = np.abs(raw[rp[:, 1], 0] - raw[rp[:, 0], -1])
    say(f"  Reference: {np.median(d_r):.3f} C between randomly paired cycles (fixed seed 2).")
    say("  (Boundary jumps close to within-run jumps and far below the random reference mean cycles were recorded back to back,")
    say("   so a cycle's starting temperature is set by the cycle before it, including across a condition change.)")
    # carry-over: y = cycle temperature minus its combination mean, x = previous cycle's temperature minus the same mean.
    # Control: the same x against the run's middle and last stable cycles. Every term is shared except closeness to the boundary,
    # so carry-over shows as a larger slope for the first cycle than for the middle cycle.
    def slope(x, y):
        x = x - x.mean(); return float((x * (y - y.mean())).sum() / (x * x).sum())
    rows = []
    for b in bounds:
        r = run_id[b]; s, e = runs[r]
        idx = [i for i in range(s, e) if stable[i]]
        if len(idx) < 5 or idx[0] != b: continue
        m = ts[stable & (combo_id == combo_id[b])].mean()
        rows.append((ts[b - 1] - m, ts[idx[0]] - m, ts[idx[len(idx) // 2]] - m, ts[idx[-1]] - m))
    rows = np.array(rows)
    x, y1, ym, yl = rows.T
    say(f"Carry-over test on {len(rows)} boundaries (x = previous cycle's TS1 minus this combination's mean;")
    say("  carry-over predicts a positive slope that is largest for the first cycle; runs with < 5 stable cycles skipped):")
    say(f"  slope for first cycle {slope(x, y1):+.3f}, middle cycle {slope(x, ym):+.3f}, last cycle {slope(x, yl):+.3f}")
    rng = np.random.default_rng(1)          # fixed seed; resampling only, no choice depends on it
    diffs = []
    for _ in range(2000):
        k = rng.integers(0, len(rows), len(rows))
        diffs.append(slope(x[k], y1[k]) - slope(x[k], ym[k]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    say(f"  first minus middle: {slope(x, y1) - slope(x, ym):+.3f}, 95% bootstrap interval [{lo:+.3f}, {hi:+.3f}] (2,000 resamples of boundaries)")
    say("  Reading: an interval entirely above 0 supports carry-over into the first cycle; an interval containing 0 does not.")

    out = Path("reports"); out.mkdir(exist_ok=True)
    (out / "day1_audit.txt").write_text("\n".join(lines_out) + "\n")
    (out / "provisional_pools.json").write_text(json.dumps(
        {"frozen": False, "note": "candidates only; no split is accepted until the team decides",
         "within_run_trial": {"gap": g, "split": SPLIT, **{k: [int(i) for i in v] for k, v in pools.items()}},
         "whole_run_candidates": candidates}))
    say("\nWrote reports/day1_audit.txt and reports/provisional_pools.json (candidates only, nothing frozen).")

if __name__ == "__main__":
    main()

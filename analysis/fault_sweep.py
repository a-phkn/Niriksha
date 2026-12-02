"""Niriksha Phase 2 addition: fault-size sweep (secondary analysis; plan in the team brief, 19 Nov 2026, before running).
Re-uses analysis/fault_injection.py unchanged (same placements, seed 0, test cars, models, pooled ranges, 45 s rule,
same 'caught' rule); only the list of fault sizes changes: too low / too high by 10%, 20%, ..., 100%.
Reports the share caught at each size (detection-vs-size curve) and, per reading and model, the smallest size caught
at least 50% and at least 90% of the time. Reads results only; writes nothing.
Usage (from the project folder): python -u -B analysis/fault_sweep.py . > reports/phase2_fault_sweep.txt
"""
import os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fault_injection.py")).read()
start = src.index("FAULTS = ["); end = src.index("\n", start)
SIZES = [round(0.1 * i, 1) for i in range(1, 11)]
src = src[:start] + f"FAULTS = [(d, s) for d in ('low', 'high') for s in {SIZES}]" + src[end:]
exec(src.split("def holm(ps):")[0])          # identical computation to the main test, new fault list only

print("NIRIKSHA PHASE 2 ADDITION: FAULT-SIZE SWEEP (secondary; test cars; same placements and rules as phase2_faults)")
print("share of 120 s faults caught, mean over cars (and seeds where a model has 3)\n")
for tg, label in TG.items():
    cars = sorted(res[tg][FAULTS[0]]["masked CNN"])
    print(f"===== {label}: {len(cars)} test cars")
    for d in ("low", "high"):
        print(f"  reads too {d:4} | " + " ".join(f"{int(s*100):>4}%" for s in SIZES))
        for m in MODELS:
            pod = [np.nanmean([res[tg][(d, s)][m][k][0] for k in cars]) for s in SIZES]
            a50 = next((f"{int(s*100)}%" for s, p in zip(SIZES, pod) if p >= 0.5), "none")
            a90 = next((f"{int(s*100)}%" for s, p in zip(SIZES, pod) if p >= 0.9), "none")
            print(f"  {m:15} | " + " ".join(f"{p*100:4.0f}%" for p in pod) + f" | 50% caught from: {a50}, 90% from: {a90}")
    print()

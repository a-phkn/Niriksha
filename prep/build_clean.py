"""Niriksha Phase 1, step 1: clean dataset + frozen car-wise folds.
Reads data_levin/*.csv (never modified). Writes data_clean/car_<id>.csv,
data_clean/folds.json and reports/clean_summary.txt.
Rules (v2) = audit v2 main rule R1 (see audit/levin_audit.py) plus fixed-code removal:
  valid rpm (300-8000), eLoad, tPos (0-100), OBD speed (0-250);
  speed == 232 is a logger code (only value above 160 km/h; cars 4, 35, 37, 53) -> speed blanked
  (missing value, row kept; dropping rows split stretches and removed 3.9 h of car 4 and 16.8 h of car 53);
  maf == 593.99 is a logger code (all other maf < 100; cars 4, 53) -> maf blanked, row kept;
  exact repeats of the previous valid second in the same trip dropped;
  continuous 1-s stretches >= 120 s kept.
  Throttle (tPos) is written blank where the car does not report it (always exactly 0.0:
  cars 2, 13, 45, 47) or reports it unreliably (car 11: 7 distinct values, 62% at 89.02,
  correlation with engine load 0.01). Car 53 throttle is kept but flagged (0.0 in 27% of
  rows above 40 km/h).
"""
import csv, json, os, random, hashlib, sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, OUT, REP = (os.path.join(ROOT, d) for d in ("data_levin", "data_clean", "reports"))
CARS = [1, 2, 4, 11, 12, 13, 35, 37, 43, 45, 47, 53]      # >= 5 usable h (audit v2)
AIRFLOW = {4, 11, 12, 13, 43, 45, 47, 53}
CORE = ["rpm", "eLoad", "tPos", "speed"]
RANGE = {"rpm": (300, 8000), "eLoad": (0, 100), "tPos": (0, 100),
         "speed": (0, 250), "maf": (0.01, 655)}
MIN_RUN, SEED = 120, 0
SPEED_CODE, MAF_CODE = 232.0, 593.99
THROTTLE = {2: "not reported", 13: "not reported", 45: "not reported", 47: "not reported",
            11: "unreliable", 53: "kept, flagged"}
# usable hours per car under audit v2 R1 (reports/levin_audit.txt), for comparison
AUDIT_R1 = {1: 14.0, 2: 17.6, 4: 6.8, 11: 6.7, 12: 33.7, 13: 25.1, 35: 13.0,
            37: 14.5, 43: 38.0, 45: 81.9, 47: 13.1, 53: 119.5}

def val(x, s):
    try:
        v = float(x)
    except ValueError:
        return None
    lo, hi = RANGE[s]
    return v if lo <= v <= hi else None

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def clean_car(car):
    segs, cur = [], []
    prev = None               # previous raw row: (trip, ts, core if valid else None, kept)
    def close():
        if len(cur) >= MIN_RUN:
            segs.append(list(cur))
        cur.clear()
    with open(os.path.join(RAW, f"{car}.csv"), newline="") as fh:
        r = csv.reader(fh)
        h = next(r)
        ix = {k: i for i, k in enumerate(h)}
        for row in r:
            trip = row[ix["tripID"]]
            ts = datetime.strptime(row[ix["timeStamp"]][:19], "%Y-%m-%d %H:%M:%S")
            core = tuple(val(row[ix[s]], s) for s in CORE)
            ok = all(v is not None for v in core)
            same_trip = prev is not None and prev[0] == trip
            rep = ok and same_trip and prev[2] == core and (ts - prev[1]).total_seconds() <= 1
            kept = ok and not rep
            if kept:
                # continue the stretch only if the previous RAW row was kept, same trip, exactly 1 s earlier
                if same_trip and prev[3] and (ts - prev[1]).total_seconds() == 1:
                    pass
                else:
                    close()
                maf = val(row[ix["maf"]], "maf") if car in AIRFLOW else None
                if maf == MAF_CODE:
                    maf = None
                cur.append((trip, ts) + core + (maf,))
            else:
                close()
            prev = (trip, ts, core if ok else None, kept)
    close()
    path = os.path.join(OUT, f"car_{car}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["car", "trip", "segment", "time", "rpm", "eLoad", "tPos", "speed", "maf"])
        for k, seg in enumerate(segs):
            for x in seg:
                tpos = "" if THROTTLE.get(car) in ("not reported", "unreliable") else x[4]
                spd = "" if x[5] == SPEED_CODE else x[5]
                w.writerow([car, x[0], k, x[1].isoformat(), x[2], x[3], tpos, spd, "" if x[6] is None else x[6]])
    n = sum(len(s) for s in segs)
    maf_n = sum(1 for s in segs for x in s if x[6] is not None)
    return dict(car=car, hours=round(n / 3600, 1), segments=len(segs),
                airflow_hours=round(maf_n / 3600, 1), sha256=sha(path))

def make_folds():
    rng = random.Random(SEED)
    a, n = sorted(AIRFLOW), sorted(set(CARS) - AIRFLOW)
    while True:
        rng.shuffle(a)
        rng.shuffle(n)
        folds = [sorted(a[2 * k:2 * k + 2] + [n[k]]) for k in range(4)]
        if not any(45 in f and 53 in f for f in folds):
            return folds

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    stats = [clean_car(c) for c in CARS]
    up = [s["car"] for s in stats if s["hours"] > AUDIT_R1[s["car"]] + 0.05]
    if up:   # v2 only removes rows, so hours can never exceed the audit
        sys.exit(f"CHECK FAILED: hours above audit for cars {up}")
    folds = make_folds()
    plan = [{"fold": k, "test": folds[k], "calibration": folds[(k + 1) % 4],
             "train": sorted(c for j, f in enumerate(folds) if j not in (k, (k + 1) % 4) for c in f)}
            for k in range(4)]
    with open(os.path.join(OUT, "folds.json"), "w") as f:
        json.dump({"seed": SEED, "rule": "audit v2 R1 + speed 232 / maf 593.99 blanked as missing, stretches >= 120 s",
                   "tuning": "last 20% (by time) of each training car", "folds": plan}, f, indent=2)
    fold_of = {c: k for k, f in enumerate(folds) for c in f}
    lines = ["NIRIKSHA CLEAN DATASET SUMMARY (rules v2: audit R1 + logger codes blanked, stretches >= 120 s)", "",
             f"{'car':>4} {'hours':>7} {'audit_R1':>9} {'segments':>9} {'airflow_h':>10} {'throttle':>14} {'test_fold':>10}"]
    for s in stats:
        lines.append(f"{s['car']:>4} {s['hours']:>7} {AUDIT_R1[s['car']]:>9} {s['segments']:>9} {s['airflow_hours']:>10} {THROTTLE.get(s['car'], 'reported'):>14} {fold_of[s['car']]:>10}")
    lines += ["", f"Total: {round(sum(s['hours'] for s in stats), 1)} h from {len(stats)} cars "
              f"({round(sum(s['airflow_hours'] for s in stats), 1)} h with airflow)",
              "Hours equal audit R1: logger codes (speed 232, maf 593.99) are blanked as missing values, rows kept.",
              "Throttle reported (usable): cars " + ", ".join(str(c) for c in CARS if THROTTLE.get(c, "reported") in ("reported", "kept, flagged")), ""]
    lines += [f"Fold {p['fold']}: test {p['test']}  calibration {p['calibration']}  train {p['train']}" for p in plan]
    lines += ["", "SHA-256 of outputs"] + [f"car_{s['car']}.csv  {s['sha256']}" for s in stats]
    with open(os.path.join(REP, "clean_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

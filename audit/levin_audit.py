# Levin OBD data audit, version 2 (read-only on data). Written 26 Oct 2026.
# Usage: python3 -B audit/levin_audit.py 1.csv 2.csv ...   (reads data_levin/; writes one JSON per car to ~/levin_check/audit3)
# Core signals: rpm, eLoad, tPos, OBD speed. Row causes: ok / empty field / out-of-range code (e.g. 255) / engine off (rpm < 300).
# Episodes of invalid rows are split into leading (trip start), trailing (trip end) and mid-trip (valid on both sides).
# Frozen rules: R1 = drop any row whose four core values equal the previous second; R2 = drop only identical runs >= 10 s.
# Usable = continuous valid 1-s stretches >= 120 s (= input window + alert persistence, current setting).
# GPS check: share of frozen runs (>= 10 s) during which gps_speed still changes.
# Levin OBD audit v2 (read-only on data). Per car: dropout causes, timestamp gaps, frozen-value sensitivity, GPS check.
import csv, json, sys, os, statistics
from datetime import datetime
D = os.path.expanduser(os.environ.get("LEVIN_DIR", "~/mnt/Desktop--MaintAI/data_levin"))
OUT = os.path.expanduser(os.environ.get("AUDIT_OUT", "~/levin_check/audit3"))
CORE = ["rpm", "eLoad", "tPos", "speed"]
RANGE = {"rpm": (0, 8000), "eLoad": (0, 100), "tPos": (0, 100), "speed": (0, 250), "maf": (0.01, 655)}
MIN_RUN = 120          # seconds; = window + alert persistence (current setting)
FROZEN_LONG = 10       # rule R2: only runs of >= 10 identical seconds are frozen
def parse(x, s):
    if x == "": return ("empty", None)
    try: v = float(x)
    except: return ("empty", None)
    lo, hi = RANGE[s]
    return ("ok", v) if lo <= v <= hi else ("code", v)
def runs_hours(flags, ts):
    # flags: list of bool valid; ts: datetimes; continuous valid 1-s runs >= MIN_RUN
    tot = 0; run = 0
    for i, f in enumerate(flags):
        if f and i > 0 and flags[i-1] and (ts[i]-ts[i-1]).total_seconds() == 1: run += 1
        else:
            if run >= MIN_RUN: tot += run
            run = 1 if f else 0
    if run >= MIN_RUN: tot += run
    return tot
def process_trip(rows, st):
    n = len(rows)
    ts = [r[0] for r in rows]
    # timestamp gaps
    for i in range(1, n):
        d = (ts[i]-ts[i-1]).total_seconds()
        k = "1s" if d == 1 else "dup" if d == 0 else "2-5s" if 1 < d <= 5 else ">5s" if d > 5 else "neg"
        st["steps"][k] += 1
    # cause of each row for core
    cause = []
    for r in rows:
        c = r[1]
        if any(c[s][0] == "empty" for s in CORE): cause.append("empty")
        elif any(c[s][0] == "code" for s in CORE): cause.append("code")
        elif c["rpm"][1] < 300: cause.append("engine_off")
        else: cause.append("ok")
    for c in cause: st["row_cause"][c] += 1
    ok = [c == "ok" for c in cause]
    # dropout episodes: invalid runs bounded by valid rows on both sides (recovering mid-trip)
    i = 0
    while i < n:
        if not ok[i]:
            j = i
            while j < n and not ok[j]: j += 1
            lead = (i == 0); trail = (j == n)
            seg = cause[i:j]
            main = max(set(seg), key=seg.count)
            if lead: st["leading"][main] += 1
            elif trail: st["trailing"][main] += 1
            else:
                st["midtrip"][main] += 1; st["midtrip_len"][main].append(j - i)
            i = j
        else: i += 1
    # frozen: identical core tuples
    keys = [tuple(r[1][s][1] for s in CORE) if o else None for r, o in zip(rows, ok)]
    rep = [False]*n
    for i in range(1, n):
        if ok[i] and ok[i-1] and keys[i] == keys[i-1] and (ts[i]-ts[i-1]).total_seconds() <= 1: rep[i] = True
    # R1: drop any row equal to previous
    r1 = [o and not p for o, p in zip(ok, rep)]
    # R2: drop rows inside identical runs of length >= FROZEN_LONG
    r2 = list(ok); i = 0
    while i < n:
        if ok[i]:
            j = i + 1
            while j < n and rep[j]: j += 1
            if j - i >= FROZEN_LONG:
                for k in range(i, j): r2[k] = False
                gs = [rows[k][2] for k in range(i, j) if rows[k][2] is not None]
                st["gps_in_frozen"].append(len(set(gs)) > 1 if len(gs) >= 5 else None)
            i = j
        else: i += 1
    st["valid_s"] += sum(ok); st["r1_s"] += sum(r1); st["r2_s"] += sum(r2)
    st["usable_r1_s"] += runs_hours(r1, ts); st["usable_r2_s"] += runs_hours(r2, ts)
    st["usable_nofilter_s"] += runs_hours(ok, ts)
    # maf support among valid rows
    st["maf_ok"] += sum(1 for r, o in zip(rows, ok) if o and r[1]["maf"][0] == "ok")
for f in sys.argv[1:]:
    st = {"steps": {"1s":0,"dup":0,"2-5s":0,">5s":0,"neg":0}, "row_cause": {"ok":0,"empty":0,"code":0,"engine_off":0},
          "leading": {"ok":0,"empty":0,"code":0,"engine_off":0}, "trailing": {"ok":0,"empty":0,"code":0,"engine_off":0},
          "midtrip": {"ok":0,"empty":0,"code":0,"engine_off":0}, "midtrip_len": {"empty":[],"code":[],"engine_off":[],"ok":[]},
          "gps_in_frozen": [], "valid_s":0, "r1_s":0, "r2_s":0, "usable_r1_s":0, "usable_r2_s":0, "usable_nofilter_s":0, "maf_ok":0, "rows":0, "trips":0}
    with open(os.path.join(D, f), newline="") as fh:
        r = csv.reader(fh); hdr = next(r); idx = {h:i for i,h in enumerate(hdr)}
        cur = None; buf = []
        for row in r:
            st["rows"] += 1
            t = row[idx["tripID"]]
            if t != cur and buf: process_trip(buf, st); st["trips"] += 1; buf = []
            cur = t
            ts = datetime.strptime(row[idx["timeStamp"]][:19], "%Y-%m-%d %H:%M:%S")
            c = {s: parse(row[idx[s]], s) for s in CORE + ["maf"]}
            g = row[idx["gps_speed"]]
            try: g = float(g)
            except: g = None
            buf.append((ts, c, g))
        if buf: process_trip(buf, st); st["trips"] += 1
    ml = {k: (len(v), statistics.median(v) if v else None) for k, v in st["midtrip_len"].items()}
    gf = [x for x in st["gps_in_frozen"] if x is not None]
    out = {k: v for k, v in st.items() if k not in ("midtrip_len", "gps_in_frozen")}
    out["midtrip_count_median_len"] = ml
    out["frozen_runs_ge10"] = len(st["gps_in_frozen"]); out["frozen_runs_gps_changing_share"] = round(sum(gf)/len(gf), 3) if gf else None
    json.dump(out, open(os.path.join(OUT, f.replace(".csv", ".json")), "w"))
    print(f, "usable_h R1", round(st["usable_r1_s"]/3600,1), "R2", round(st["usable_r2_s"]/3600,1), flush=True)

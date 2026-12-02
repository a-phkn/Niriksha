"""Niriksha Phase 1, step 3: multilingual template messages with an automatic fact-check.
Message types (all from fixed templates, no generated text):
  alert       - reading has stayed outside its expected (calibrated) range for a set time
  recovered   - reading is back inside its expected range
  stale       - all core readings unchanged for >= 10 s (audit rule: logger freeze, GPS kept moving
                in 76-100% of such runs in cars 4, 23, 35, 46); alerts paused
  unsupported - the car does not report a reading (e.g. throttle missing in 5 cars); shown at setup
Optional confidence line on alerts (28 Oct 2026): evidence keys cov_k, cov_n -> "about k in n times", the measured
share of normal readings inside the calibrated range on unseen test cars (frequency wording: Gigerenzer & Hoffrage 1995).
Optional "why" line on alerts (28 Oct 2026), at most one, chosen by fixed rule from measured facts only:
  others_out (another monitored reading also outside its range) > stopped > moderate > others_in.
  Evidence must be consistent: speed_kmh <= 0.5 for 'stopped', 10 < speed_kmh <= 40 for 'moderate'; 'others' lists
  each other monitored reading with inside = True/False. Counts k, m of n come from the test results.
Usage: python3 alerts/alerts.py   -> writes reports/alert_examples.txt
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
T = json.load(open(os.path.join(HERE, "templates.json"), encoding="utf-8"))
NUM = re.compile(r"\d+(?:\.\d+)?")
STALE_MIN_S = 10      # same threshold as the audit's frozen-run check (rule R2)

def fmt(x):
    """One decimal place, trailing .0 removed, so a number is written the same way everywhere."""
    s = f"{x:.1f}"
    return s[:-2] if s.endswith(".0") else s

def duration_text(sec, lang, kind="alert"):
    t = T[lang]
    keys = ("stale_minutes", "stale_seconds") if kind == "stale" else ("minutes", "seconds")
    return t[keys[0]].format(n=fmt(sec / 60)) if sec >= 120 else t[keys[1]].format(n=fmt(sec))

def dur_number(sec):
    """Durations under 2 minutes are shown in seconds, longer ones in minutes."""
    return fmt(sec / 60 if sec >= 120 else sec)

def make(kind, ev, lang):
    t, u = T[lang], T["units"]
    if kind == "alert":
        if ev["low"] <= ev["value"] <= ev["high"]:
            raise ValueError("no alert: value is inside the expected range")
        d = "above" if ev["value"] > ev["high"] else "below"
        msg = t["template"].format(reading=t["readings"][ev["reading"]], direction=t["direction"][d],
                                   value=fmt(ev["value"]), low=fmt(ev["low"]), high=fmt(ev["high"]),
                                   unit=u[ev["reading"]], duration=duration_text(ev["duration_s"], lang),
                                   desc=t["desc"][ev["reading"]])
        if "cov_k" in ev:
            if not 0 < ev["cov_k"] <= ev["cov_n"]: raise ValueError("confidence must be k in n with 0 < k <= n")
            msg += " " + t["confidence"].format(k=ev["cov_k"], n=ev["cov_n"])
        if "why" in ev:
            problems = why_consistency(ev)
            if problems: raise ValueError("why line not supported by evidence: " + "; ".join(problems))
            w = ev["why"]; other = t["readings"][ev["why_other"]] if w == "others_out" else ""
            msg += " " + t["why"][w].format(k=ev.get("why_k"), m=ev.get("why_m"), n=ev.get("why_n"), other=other)
        return msg
    if kind == "recovered":
        if not ev["low"] <= ev["value"] <= ev["high"]:
            raise ValueError("not recovered: value is outside the expected range")
        return t["recovered"].format(reading=t["readings"][ev["reading"]], value=fmt(ev["value"]),
                                     low=fmt(ev["low"]), high=fmt(ev["high"]), unit=u[ev["reading"]])
    if kind == "stale":
        if ev["duration_s"] < STALE_MIN_S:
            raise ValueError(f"not stale: unchanged for less than {STALE_MIN_S} s")
        return t["stale"].format(duration=duration_text(ev["duration_s"], lang, "stale"))
    if kind == "unsupported":
        name = t["readings"][ev["reading"]]
        if lang == "en":
            name = name[0].lower() + name[1:]          # mid-sentence in English
        return t["unsupported"].format(reading=name)
    raise ValueError(kind)

def why_consistency(ev):
    """The chosen 'why' line must follow from the evidence and the fixed priority rule."""
    p, w, sp = [], ev["why"], ev.get("speed_kmh")
    others = ev.get("others", [])
    out_others = [o["reading"] for o in others if not o["inside"]]
    want = ("others_out" if out_others else "stopped" if sp is not None and sp <= 0.5
            else "moderate" if sp is not None and 10 < sp <= 40 else "others_in" if others else None)
    if w != want: p.append(f"rule gives '{want}', message uses '{w}'")
    if w == "others_out" and ev.get("why_other") not in out_others: p.append("named reading is not outside its range")
    if w in ("stopped", "moderate") and not (0 <= ev.get("why_m", -1) <= ev.get("why_n", -1) and (w == "moderate" or 0 <= ev.get("why_k", -1) <= ev["why_n"])):
        p.append("car counts are not valid")
    return p

def fact_check(kind, msg, ev, lang):
    """Numbers in the message must equal the evidence numbers exactly (none extra, none missing);
    reading name and direction must match the evidence."""
    t = T[lang]; problems = []
    allowed = {"alert": lambda: {fmt(ev["value"]), fmt(ev["low"]), fmt(ev["high"]), dur_number(ev["duration_s"])}
                         | ({str(ev["cov_k"]), str(ev["cov_n"])} if "cov_k" in ev else set())
                         | ({str(ev[x]) for x in ("why_k", "why_m", "why_n") if ev.get("why") == "stopped" and x in ev}
                            | {str(ev[x]) for x in ("why_m", "why_n") if ev.get("why") == "moderate" and x in ev}),
               "recovered": lambda: {fmt(ev["value"]), fmt(ev["low"]), fmt(ev["high"])},
               "stale": lambda: {dur_number(ev["duration_s"])},
               "unsupported": lambda: set()}[kind]()
    found = NUM.findall(msg)
    extra = [n for n in found if n not in allowed]
    missing = [n for n in allowed if n not in found]
    if extra: problems.append(f"numbers not in evidence: {extra}")
    if missing: problems.append(f"evidence numbers missing: {missing}")
    name = t["readings"].get(ev.get("reading"), "")
    if "reading" in ev and kind != "stale" and name not in msg and (name[:1].lower() + name[1:]) not in msg:
        problems.append("reading name does not match evidence")
    if kind == "alert":
        want = "above" if ev["value"] > ev["high"] else "below"
        other = "below" if want == "above" else "above"
        if t["direction"][want] not in msg or t["direction"][other] in msg.replace(t["direction"][want], ""):
            problems.append(f"direction does not match evidence (expected '{want}')")
    if kind == "alert" and "why" in ev:
        problems += why_consistency(ev)
        if ev["why"] == "others_out" and t["readings"][ev["why_other"]] not in msg:
            problems.append("the other reading named in the why line does not match evidence")
    if kind == "recovered" and not ev["low"] <= ev["value"] <= ev["high"]:
        problems.append("value is not inside the range")
    return problems

if __name__ == "__main__":
    cases = [
        ("alert", {"reading": "eLoad", "value": 74.5, "low": 18.0, "high": 41.2, "duration_s": 150}),
        ("alert", {"reading": "maf", "value": 1.2, "low": 3.4, "high": 9.8, "duration_s": 45}),
        ("alert", {"reading": "tPos", "value": 63.0, "low": 12.5, "high": 30.0, "duration_s": 300}),
        ("recovered", {"reading": "eLoad", "value": 35.6, "low": 18.0, "high": 41.2}),
        ("stale", {"duration_s": 95}),
        ("unsupported", {"reading": "tPos"}),
    ]
    out = ["NIRIKSHA MESSAGE EXAMPLES (Phase 1, step 3). Evidence values are illustrative, not model output.",
           "Alert wording reviewed by native speakers (27 Oct 2026); 'What this reading shows', recovered, stale and",
           "unsupported messages added 27 Oct 2026: Hindi reviewed, Kannada review pending.", ""]
    for kind, ev in cases:
        out.append(f"[{kind}] evidence: " + json.dumps(ev))
        for lang in ["en", "hi", "kn"]:
            m = make(kind, ev, lang); p = fact_check(kind, m, ev, lang)
            out.append(f"  [{lang}] {m}")
            out.append(f"       fact-check: {'PASS' if not p else 'FAIL ' + str(p)}")
        out.append("")
    ev = cases[0][1]
    bad = make("alert", ev, "en").replace("74.5", "47.5").replace("above", "below")
    out += ["Deliberately broken alert (should FAIL):", "  " + bad, "  fact-check: " + str(fact_check("alert", bad, ev, "en"))]
    bad2 = make("stale", {"duration_s": 95}, "en").replace("95", "59")
    out += ["Deliberately broken stale message (should FAIL):", "  " + bad2,
            "  fact-check: " + str(fact_check("stale", bad2, {"duration_s": 95}, "en"))]
    for kind, ev, why in [("alert", {"reading": "eLoad", "value": 30, "low": 18, "high": 41, "duration_s": 120}, "in-range value"),
                          ("recovered", {"reading": "eLoad", "value": 50, "low": 18, "high": 41}, "out-of-range value"),
                          ("stale", {"duration_s": 5}, "5 s unchanged")]:
        try:
            make(kind, ev, "en"); out.append(f"ERROR: {why} produced a {kind} message")
        except ValueError as e:
            out.append(f"Correctly refused: {why} -> no {kind} message ({e}).")
    open(os.path.join(ROOT, "reports", "alert_examples.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))

#!/usr/bin/env python3
"""Drop the stage B/C rows of given camera periods so stage_b_detect.py and stage_c_size.py (both resumable) redo only
those, after a calibration change. Usage: python rerun_periods.py drop p1 p2 ...   then run B and C, then
python rerun_periods.py sort   (puts detections.csv, pairs_done.csv and sizes.csv back in pair order)."""
import csv, os, sys
import bl_common as B

def rd(p):
    with open(p, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f); return list(r), r.fieldnames

def wr(p, rows, fn):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fn); w.writeheader(); w.writerows(rows)

cmd, args = sys.argv[1], sys.argv[2:]
files = [os.path.join(B.OUT, n) for n in ("detections.csv", "pairs_done.csv", "sizes.csv")]
if cmd == "drop":
    bad = {f"dec_mar_{a}" if not a.startswith(("dec", "oct", "aut")) else a for a in args}
    for p in files:
        rows, fn = rd(p); keep = [r for r in rows if r["key"].split("|")[0] not in bad]
        wr(p, keep, fn); print(os.path.basename(p), len(rows), "->", len(keep))
    sd = os.path.join(B.OUT, "sizes_done.txt")
    ks = open(sd, encoding="utf-8").read().split("\n")
    keep = [k for k in ks if k and k.split("|")[0] not in bad]
    open(sd, "w", encoding="utf-8").write("\n".join(keep) + ("\n" if keep else "")); print("sizes_done", len(ks), "->", len(keep))
else:
    order = {B.key(r): i for i, r in enumerate(B.release_pairs())}
    for p in files:
        rows, fn = rd(p); n = len(rows)
        rows.sort(key=lambda r: (order.get(r["key"], 10**9), int(r.get("det") or 0)))
        wr(p, rows, fn); print(os.path.basename(p), n)

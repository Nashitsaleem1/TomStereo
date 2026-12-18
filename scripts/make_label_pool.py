#!/usr/bin/env python3
"""The pairs to label: one stereo pair per clock hour, day and night, from every source, with its camera period.

    python scripts/make_label_pool.py

Reads results/pairs.csv (Dec 2025 - Mar 2026), results/autumn_pairs.csv (Oct week and 26 Oct - 25 Nov 2026) and
results/camera_moves.csv (find_camera_moves.py). Keeps pairs whose two images are intact, then the first pair of
each clock hour. Each pair gets the period it belongs to (source_pN, numbered between detected camera moves), so
labelling batches can stop at a move. Writes results/label_pool.csv, the input of
    python labeltool/manage.py import-batches "Data journal paper/results/label_pool.csv"

    python scripts/make_label_pool.py --copy-to D:/pool_upload
also copies just the pool's images (about 12 GB) into that folder, keeping their paths below "E:/Masters AI GTU", so
the folder can be uploaded to the server and imported there with --path-from / --path-to (see labeltool/DEPLOY.md).
"""
import argparse
import shutil
import csv
import datetime as dt
import os
from collections import Counter

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


BASE = r"E:\Masters AI GTU"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-to", help="also copy the pool's images into this folder (for uploading to the server)")
    args = ap.parse_args()
    rows = []
    for r in csv.DictReader(open(os.path.join(RES, "pairs.csv"), encoding="utf-8")):
        rows.append(dict(r, source="dec_mar"))
    rows += list(csv.DictReader(open(os.path.join(RES, "autumn_pairs.csv"), encoding="utf-8")))
    rows = [r for r in rows if r["left_intact"] == "1" and r["right_intact"] == "1"]
    moves = {}
    for m in csv.DictReader(open(os.path.join(RES, "camera_moves.csv"), encoding="utf-8")):
        moves.setdefault(m["source"], []).append(dt.datetime.fromisoformat(m["first_after"]))
    seen, pool = set(), []
    for r in sorted(rows, key=lambda r: (r["source"], r["left_time"])):
        t = dt.datetime.fromisoformat(r["left_time"])
        hour = (r["source"], t.strftime("%Y-%m-%d %H"))
        if hour in seen:
            continue
        seen.add(hour)
        k = 1 + sum(1 for m in moves.get(r["source"], []) if t >= m)
        pool.append(dict(source=r["source"], period=f"{r['source']}_p{k}", left_time=r["left_time"],
                         right_time=r["right_time"], left_path=r["left_path"], right_path=r["right_path"]))
    with open(os.path.join(RES, "label_pool.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["source", "period", "left_time", "right_time", "left_path", "right_path"])
        w.writeheader()
        w.writerows(pool)
    if args.copy_to:
        n = 0
        for p in pool:
            for side in ("left_path", "right_path"):
                rel = os.path.relpath(p[side], BASE)
                dst = os.path.join(args.copy_to, rel)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(p[side], dst)
                    n += 1
        print(f"copied {n} images into {args.copy_to}")
    by_src = Counter(p["source"] for p in pool)
    print(f"{len(pool)} pairs: " + ", ".join(f"{s} {n}" for s, n in by_src.items()) +
          f"; {len({p['period'] for p in pool})} camera periods")
    for s in by_src:
        per = Counter(p["period"] for p in pool if p["source"] == s)
        print(f"  {s}: " + ", ".join(f"{k.split('_p')[-1]}:{v}" for k, v in sorted(per.items(), key=lambda kv: int(kv[0].split('_p')[-1]))))


if __name__ == "__main__":
    main()

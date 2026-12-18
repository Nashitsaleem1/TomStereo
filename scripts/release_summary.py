#!/usr/bin/env python3
"""Counts of what the release contains, per session, for the Data Records section and Table 2.

Input: results/calib/pair_calibration.csv (the released, calibrated pairs), results/person_frames.csv (removed
frames), results/exposure_flags.csv, results/pairs.csv (repeat-shot numbers), results/camera_periods.csv.
Output: results/release_summary.md (human-readable, every number with its definition) and
results/release_per_day.csv (pairs per calendar day and session, for Fig. 2).
"""
import collections
import csv
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402

SESS = {"dec_mar": "26 Dec 2025 - 26 Mar 2026", "oct_week": "6 - 13 Oct 2026", "autumn": "26 Oct - 25 Nov 2026"}


def session(period):
    return period.rsplit("_p", 1)[0]


def main():
    pairs = B.release_pairs()
    removed = list(csv.DictReader(open(os.path.join(B.RES, "person_frames.csv"), encoding="utf-8")))
    periods = list(csv.DictReader(open(os.path.join(B.RES, "camera_periods.csv"), encoding="utf-8")))
    by = collections.defaultdict(list)
    for r in pairs:
        by[session(r["period"])].append(r)

    per_day = collections.Counter((session(r["period"]), r["left_time"][:10]) for r in pairs)
    with open(os.path.join(B.RES, "release_per_day.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session", "date", "pairs"])
        for (s, d), n in sorted(per_day.items(), key=lambda x: x[0][1]):
            w.writerow([s, d, n])

    L = ["# What the release contains (scripts/release_summary.py)", "",
         "A pair = one left and one right JPEG, 2592 x 1944. Released pairs = rows of "
         "results/calib/pair_calibration.csv minus any pair that lost a frame to the privacy/exposure removal list "
         "(results/person_frames.csv). Night = left time before 07:00 or from 17:00 (rough; lamps run 08:00-00:00). "
         "Washed out = either frame has more than 20 % of pixels >= 250 at 1/8 size (results/exposure_flags.csv).",
         "",
         "| Session | Dates | Camera periods | Pairs | Images | Calendar days | Days with pairs | Night pairs | "
         "Washed-out pairs (kept, flagged) | Repeat shots s2/s3 | Row correction measured / interpolated / none |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = collections.Counter()
    for s in ("dec_mar", "oct_week", "autumn"):
        rs = by[s]
        d0 = dt.date.fromisoformat(min(r["left_time"][:10] for r in rs))
        d1 = dt.date.fromisoformat(max(r["left_time"][:10] for r in rs))
        days = len({r["left_time"][:10] for r in rs})
        night = sum(1 - r["day"] for r in rs)
        wash = sum(r["washed_out"] for r in rs)
        rep = sum(r["shot"] in ("2", "3") for r in rs)
        src = collections.Counter(r["row_source"] for r in rs)
        npd = sum(p["source"] == s for p in periods)
        L.append(f"| {s} | {SESS[s]} | {npd} | {len(rs):,} | {2 * len(rs):,} | {(d1 - d0).days + 1} | {days} | "
                 f"{night:,} | {wash:,} | {rep:,} | {src['measured']:,} / {src['interpolated']:,} / "
                 f"{src.get('none', 0) + src.get('missing', 0):,} |")
        for k, v in (("pairs", len(rs)), ("night", night), ("wash", wash), ("rep", rep), ("days", days),
                     ("periods", npd)):
            tot[k] += v
    L.append(f"| all | | {tot['periods']} | {tot['pairs']:,} | {2 * tot['pairs']:,} | | {tot['days']} | "
             f"{tot['night']:,} | {tot['wash']:,} | {tot['rep']:,} | |")
    rm = collections.Counter()
    for r in removed:
        p = r["path"]
        rm["dec_mar" if ("Nashit Work" in p) else ("oct_week" if "nashit_cam\\" in p or "nashit_cam/" in p
                                                   else "autumn")] += 1
    L += ["", f"Frames removed (person in view or overexposed, with their pair partners): {len(removed)} "
              f"({', '.join(f'{k} {v}' for k, v in sorted(rm.items()))}).",
          "Unusable frames before release (empty or truncated JPEG, Dec-Mar only; results/scan_summary.txt): 283, "
          "plus 5 cam0 frames found truncated on 14 Dec 2026 (results/truncated_frames_extra.csv; their 5 pairs are "
          "not released). Another 191 released frames lack the JPEG end marker but decode completely. "
          "Autumn and October-week frames: none damaged (results/autumn_summary.txt).",
          "", "Pairs per hour of day (left time), all sessions:", ""]
    hours = collections.Counter(r["hour"] for r in pairs)
    L.append(" ".join(f"{h:02d}h:{hours[h]}" for h in range(24)))
    open(os.path.join(B.RES, "release_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

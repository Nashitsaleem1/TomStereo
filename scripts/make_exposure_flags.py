#!/usr/bin/env python3
"""Exposure flag for every usable frame (decided 7 Dec 2026: washed-out frames stay in the release, flagged).

For each frame in results/person_scan.csv (all usable frames of both cameras, Dec-Mar and autumn) the frame is read
at 1/8 size in greyscale and two numbers are kept:
  - mean_grey: mean grey level (0-255);
  - clipped:   fraction of pixels at 250 or above (blown out).
A frame is flagged washed_out = 1 when clipped > 0.20. in_release = 1 exactly for the 13,258 released images (left or
right image of a pair in bl_common.release_pairs(): calibrated, both frames intact, neither on the removal list
results/person_frames.csv). Frames that are usable but have no released partner have in_release = 0.

Writes results/exposure_flags.csv with: source, camera, time, path, mean_grey, clipped, washed_out, in_release.
Unreadable frames get mean_grey = clipped = -1 and washed_out = -1.

Usage: python make_exposure_flags.py            (measure every frame and write the file)
       python make_exposure_flags.py release    (only rewrite in_release from the current release list)
"""
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

CLIP_LEVEL, CLIP_FRACTION = 250, 0.20
OUT = os.path.join(C.RES_DIR, "exposure_flags.csv")


def measure(path):
    im = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if im is None:
        return -1.0, -1.0
    return round(float(im.mean()), 1), round(float((im >= CLIP_LEVEL).mean()), 4)


def main():
    frames = list(csv.DictReader(open(os.path.join(C.RES_DIR, "person_scan.csv"), encoding="utf-8")))
    removed = {r["path"] for r in csv.DictReader(open(os.path.join(C.RES_DIR, "person_frames.csv"), encoding="utf-8"))}
    with ThreadPoolExecutor(8) as pool:
        stats = list(pool.map(measure, [f["path"] for f in frames]))
    n_flag = n_kept_flag = 0
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "camera", "time", "path", "mean_grey", "clipped", "washed_out", "in_release"])
        for f, (m, cl) in zip(frames, stats):
            flag = -1 if cl < 0 else int(cl > CLIP_FRACTION)
            keep = int(f["path"] in released())
            n_flag += flag == 1
            n_kept_flag += flag == 1 and keep
            w.writerow([f["source"], f["camera"], f["time"], f["path"], m, cl, flag, keep])
    print(f"{len(frames)} frames; {n_flag} washed out (>{CLIP_FRACTION:.0%} of pixels >= {CLIP_LEVEL}); "
          f"{n_kept_flag} of them stay in the release, flagged -> {OUT}")


_REL = None


def released():
    global _REL
    if _REL is None:
        import bl_common as B
        _REL = {r[k] for r in B.release_pairs() for k in ("left_path", "right_path")}
    return _REL


def update_release():
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    have = {r["path"] for r in rows}
    # the 22 cam0 frames released from their backup copy (images9; scan_summary.txt) were measured on the damaged
    # original path: the original row stays (in_release 0) and the copy gets its own row
    import re
    for path in sorted(released() - have):
        m, cl = measure(path)
        cam, d, t = re.match(r"(cam\d)_\d+_(\d{4}-\d\d-\d\d)_(\d\d-\d\d-\d\d)", os.path.basename(path)).groups()
        rows.append(dict(source="images9_copy", camera=cam, time=f"{d} {t.replace('-', ':')}", path=path,
                         mean_grey=m, clipped=cl, washed_out=-1 if cl < 0 else int(cl > CLIP_FRACTION), in_release=1))
    for r in rows:
        r["in_release"] = int(r["path"] in released())
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    kept = [r for r in rows if r["in_release"] == 1]
    print(f"in_release = 1 for {len(kept)} frames; washed out among them: "
          f"{sum(r['washed_out'] == '1' for r in kept)}; missing from this file: {len(released()) - len(kept)}")


if __name__ == "__main__":
    update_release() if sys.argv[1:] == ["release"] else main()

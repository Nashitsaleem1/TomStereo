#!/usr/bin/env python3
"""Scan the autumn 2026 captures and pair the two cameras. Reads files only, never writes there.

    python scripts/scan_autumn.py

Sources (under Thesis/):
  nashit_cam/images/cam0, cam1    6 to 13 Oct 2026 (the October week; hourly at first, then every 30 min)
  nashit_cam2/images/cam0, cam1   26 Oct to 25 Nov 2026, every 30 min
Both cameras are triggered together, so the file names carry the same time stamp; sequence numbers are not used
(cam1 started one frame earlier in nashit_cam2, so its counter is offset). Pairs: each cam0 frame takes the nearest
unused cam1 frame within 90 s. Frame status as in scan_archive.py (ok, no_end_marker, truncated, empty).

Outputs in results/: autumn_frames.csv, autumn_pairs.csv, autumn_summary.txt.
"""
import bisect
import csv
import datetime as dt
import os
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scan_archive import NAME, USABLE, status   # noqa: E402

THESIS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SOURCES = {"oct_week": os.path.join(THESIS, "nashit_cam", "images"),
           "autumn": os.path.join(THESIS, "nashit_cam2", "images")}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MAX_LAG = 90


def collect():
    frames = []
    for src, root in SOURCES.items():
        for cam in ("cam0", "cam1"):
            folder = os.path.join(root, cam)
            for name in sorted(os.listdir(folder)):
                m = NAME.match(name)
                if not m:
                    continue
                t = dt.datetime.strptime(f"{m.group(3)} {m.group(4)}:{m.group(5)}:{m.group(6)}", "%Y-%m-%d %H:%M:%S")
                path = os.path.join(folder, name)
                frames.append(dict(source=src, camera=cam, seq=int(m.group(2)), time=t, bytes=os.path.getsize(path),
                                   status=status(path), path=path))
    return frames


def pair(frames):
    right = sorted((f for f in frames if f["camera"] == "cam1"), key=lambda f: f["time"])
    rt = [f["time"] for f in right]
    used, pairs = set(), []
    for f in sorted((f for f in frames if f["camera"] == "cam0"), key=lambda f: f["time"]):
        i = bisect.bisect_left(rt, f["time"] - dt.timedelta(seconds=MAX_LAG))
        best = None
        while i < len(rt) and rt[i] <= f["time"] + dt.timedelta(seconds=MAX_LAG):
            if i not in used and (best is None or abs((rt[i] - f["time"]).total_seconds()) <
                                  abs((rt[best] - f["time"]).total_seconds())):
                best = i
            i += 1
        if best is not None:
            used.add(best)
            r = right[best]
            pairs.append(dict(source=f["source"], left_time=f["time"], right_time=r["time"],
                              lag_s=(r["time"] - f["time"]).total_seconds(),
                              left_intact=int(f["status"] in USABLE), right_intact=int(r["status"] in USABLE),
                              left_path=f["path"], right_path=r["path"]))
    return pairs, len(right) - len(used)


def main():
    frames = collect()
    pairs, unpaired_right = pair(frames)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "autumn_frames.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "camera", "seq", "time", "bytes", "status", "path"])
        for f in sorted(frames, key=lambda f: (f["time"], f["camera"])):
            w.writerow([f["source"], f["camera"], f["seq"], f["time"], f["bytes"], f["status"], f["path"]])
    with open(os.path.join(OUT, "autumn_pairs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "left_time", "right_time", "lag_s", "left_intact", "right_intact", "left_path", "right_path"])
        for p in pairs:
            w.writerow([p["source"], p["left_time"], p["right_time"], p["lag_s"], p["left_intact"], p["right_intact"],
                        p["left_path"], p["right_path"]])
    lines = []
    for src in SOURCES:
        fs = [f for f in frames if f["source"] == src]
        ps = [p for p in pairs if p["source"] == src]
        good = [p for p in ps if p["left_intact"] and p["right_intact"]]
        days = sorted({p["left_time"].date() for p in ps})
        gaps = sorted(((b["left_time"] - a["left_time"]).total_seconds() / 3600, a["left_time"])
                      for a, b in zip(ps, ps[1:]))[-3:]
        lines += [f"== {src}: {SOURCES[src]}",
                  f"frames: {Counter(f['camera'] for f in fs)}; status: {Counter(f['status'] for f in fs)}",
                  f"pairs: {len(ps)}, both intact: {len(good)}; lag s: {Counter(p['lag_s'] for p in ps).most_common(4)}",
                  f"from {ps[0]['left_time']} to {ps[-1]['left_time']}, {len(days)} days with pairs",
                  f"median interval min: {statistics.median((b['left_time'] - a['left_time']).total_seconds() / 60 for a, b in zip(ps, ps[1:])):.1f}",
                  "longest gaps (h, after): " + "; ".join(f"{h:.1f} after {t}" for h, t in reversed(gaps)), ""]
    lines.append(f"cam1 frames left without a cam0 partner: {unpaired_right}")
    open(os.path.join(OUT, "autumn_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

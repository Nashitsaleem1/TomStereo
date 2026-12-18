#!/usr/bin/env python3
"""Scan the greenhouse time-lapse archive and count stereo pairs per day. Reads files only, never writes there.

    python scripts/scan_archive.py

Sources (all under Project/Nashit Work):
  December, tomatoes: greenhouse (cam*_ files only, from 26 Dec 15:04), images7, images8.
  Not scanned: images0, images1, images, images3, images4 (19 to 26 Dec 2025). They show a snake plant in a grow
  box with three cameras, not the tomatoes (checked by eye on 2026-11-19), so they are not part of the dataset.
  Main stream: upload_img_to_drive/images/cam0 and cam1 (2 Jan to 26 Mar 2026).
  images9/cam0 is read only as a backup copy of main-stream frames (same file name).
Left out: fun (rig tuning on 29 Dec), images9 test and white-balance folders, the WIN_* webcam shots.

Frame status: "ok" when the JPEG end marker (FF D9) is in the last 4 KB; otherwise the frame is fully decoded
with Pillow: "no_end_marker" when it decodes (all image data present, only the marker missing), "truncated"
when it does not, "empty" for a 0-byte file. A frame is usable when its status is ok or no_end_marker.
A damaged main-stream cam0 frame with a usable images9 copy (same file name) counts as usable; the copy is recorded.
Frames are de-duplicated by camera, time stamp and shot (images and images3 overlap).
Pairs: each cam0 frame takes the nearest unused cam1 frame with the same shot index, 0 to 90 s later
(the same rule as the fixed bulk_processing scripts; sequence numbers are not used, because a second capture
loop ran from 6 March with its own counter).

Outputs in results/: frames.csv, pairs.csv, coverage_per_day.csv, scan_summary.txt.
"""
import bisect
import csv
import datetime as dt
import os
import re
import statistics
from collections import Counter, defaultdict

ROOT = r"E:\Masters AI GTU\Project\Nashit Work"
DEC = ["greenhouse", "images7", "images8"]   # tomato folders only; see the docstring
MAIN = os.path.join(ROOT, "upload_img_to_drive", "images")
BACKUP = os.path.join(ROOT, "images9", "cam0")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
NAME = re.compile(r"^(cam[012])_(\d+)_(\d{4}-\d\d-\d\d)_(\d\d)-(\d\d)-(\d\d)(?:_s(\d))?\.jpg$", re.I)
MAX_LAG = 90  # seconds


def status(path):
    size = os.path.getsize(path)
    if size == 0:
        return "empty"
    with open(path, "rb") as f:
        f.seek(max(0, size - 4096))
        if b"\xff\xd9" in f.read():
            return "ok"
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.load()
        return "no_end_marker"
    except (OSError, SyntaxError):
        return "truncated"


USABLE = {"ok", "no_end_marker"}


def walk(folder, recursive):
    if recursive:
        for d, _, files in os.walk(folder):
            for n in files:
                yield d, n
    else:
        for n in os.listdir(folder):
            yield folder, n


def collect():
    frames = {}
    sources = [(os.path.join(ROOT, d), d, d == "greenhouse") for d in DEC]
    sources += [(os.path.join(MAIN, c), "main", False) for c in ("cam0", "cam1")]
    for folder, label, rec in sources:
        for d, n in walk(folder, rec):
            m = NAME.match(n)
            if not m:
                continue
            cam, seq, day, hh, mm, ss, shot = m.groups()
            t = dt.datetime.fromisoformat(f"{day} {hh}:{mm}:{ss}")
            key = (cam.lower(), t, int(shot or 1))
            if key in frames:
                continue
            p = os.path.join(d, n)
            st = status(p)
            backup = ""
            if st not in USABLE and label == "main" and cam.lower() == "cam0":
                b = os.path.join(BACKUP, n)
                if os.path.exists(b) and status(b) in USABLE:
                    backup = b
            frames[key] = dict(source=label, cam=key[0], seq=int(seq), time=t, shot=key[2],
                               size=os.path.getsize(p), status=st, intact=st in USABLE or bool(backup),
                               path=p, backup=backup)
    return frames


def pair(frames):
    right = defaultdict(list)  # shot -> sorted cam1 times
    for (cam, t, shot), f in frames.items():
        if cam == "cam1":
            right[shot].append(t)
    for v in right.values():
        v.sort()
    used = set()
    pairs = []
    for (cam, t, shot), f in sorted(frames.items(), key=lambda kv: kv[0][1]):
        if cam != "cam0":
            continue
        times = right[shot]
        i = bisect.bisect_left(times, t)
        while i < len(times) and (times[i] - t).total_seconds() <= MAX_LAG:
            if (shot, times[i]) not in used:
                used.add((shot, times[i]))
                g = frames[("cam1", times[i], shot)]
                pairs.append((f, g))
                break
            i += 1
    return pairs


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = collect()
    pairs = pair(frames)

    with open(os.path.join(OUT, "frames.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "camera", "seq", "time", "shot", "bytes", "status", "usable", "path", "usable_copy"])
        for f in sorted(frames.values(), key=lambda f: (f["time"], f["cam"])):
            w.writerow([f["source"], f["cam"], f["seq"], f["time"].isoformat(sep=" "), f["shot"], f["size"],
                        f["status"], int(f["intact"]), f["path"], f["backup"]])

    with open(os.path.join(OUT, "pairs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "left_time", "right_time", "lag_s", "shot", "left_intact", "right_intact",
                    "left_path", "right_path"])
        for f, g in pairs:
            w.writerow([f["source"], f["time"].isoformat(sep=" "), g["time"].isoformat(sep=" "),
                        int((g["time"] - f["time"]).total_seconds()), f["shot"], int(f["intact"]),
                        int(g["intact"]), f["backup"] or f["path"], g["path"]])

    day = defaultdict(Counter)
    for f, g in pairs:
        d = f["time"].date()
        good = f["intact"] and g["intact"]
        day[d]["pairs"] += 1
        day[d]["intact" if good else "damaged"] += 1
        if f["shot"] == 1:
            day[d]["cycles"] += 1
            day[d]["cycles_intact" if good else "cycles_damaged"] += 1
    first, last = min(day), max(day)
    with open(os.path.join(OUT, "coverage_per_day.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cols = ["pairs", "intact", "damaged", "cycles", "cycles_intact", "cycles_damaged"]
        w.writerow(["date"] + cols)
        d = first
        while d <= last:
            w.writerow([d.isoformat()] + [day[d][c] for c in cols])
            d += dt.timedelta(days=1)

    # summary
    lines = []
    by_src = Counter((f["source"], f["cam"]) for f in frames.values())
    lines.append("Unique frames by source and camera:")
    for k in sorted(by_src):
        lines.append(f"  {k[0]:<10} {k[1]}  {by_src[k]}")
    st = Counter((f["cam"], f["status"]) for f in frames.values() if f["status"] != "ok")
    lines.append("Frames not ok, by camera and status: " + ", ".join(f"{c} {s}: {n}" for (c, s), n in sorted(st.items())))
    dmg = [f for f in frames.values() if not f["intact"]]
    rec = [f for f in frames.values() if f["backup"]]
    lines.append(f"Unusable frames (no usable copy): {len(dmg)}  by camera {dict(Counter(f['cam'] for f in dmg))}")
    lines.append(f"Main-stream cam0 frames replaced by their images9 copy: {len(rec)}")
    lines.append(f"Stereo pairs: {len(pairs)}  (cam0 frames {sum(1 for k in frames if k[0] == 'cam0')})")
    for src in ["dec", "main"]:
        ps = [(f, g) for f, g in pairs if (f["source"] == "main") == (src == "main")]
        if ps:
            lags = [(g["time"] - f["time"]).total_seconds() for f, g in ps]
            lines.append(f"  {src}: {len(ps)} pairs, both intact {sum(f['intact'] and g['intact'] for f, g in ps)},"
                         f" right-camera lag median {statistics.median(lags):.0f} s, max {max(lags):.0f} s")
    days_with = [d for d in day if day[d]["pairs"]]
    lines.append(f"Days: {first} to {last}, {(last - first).days + 1} calendar days, {len(days_with)} with pairs")
    s1 = sorted(f["time"] for k, f in frames.items() if k[0] == "cam0" and k[2] == 1)
    for a, b, lab in [("2025-12-19", "2026-01-02", "December"), ("2026-01-03", "2026-02-01", "January"),
                      ("2026-02-01", "2026-03-05", "February"), ("2026-03-07", "2026-03-27", "March")]:
        ts = [t for t in s1 if dt.datetime.fromisoformat(a) <= t < dt.datetime.fromisoformat(b)]
        gaps = [(y - x).total_seconds() / 60 for x, y in zip(ts, ts[1:]) if (y - x).total_seconds() < 3 * 3600]
        if gaps:
            lines.append(f"  {lab}: median interval between shot-1 frames {statistics.median(gaps):.1f} min")
    shots = Counter((f["time"].strftime("%Y-%m"), f["shot"]) for f, g in pairs)
    lines.append("Pairs by month and shot: " + ", ".join(f"{m} s{s}: {n}" for (m, s), n in sorted(shots.items())))
    text = "\n".join(lines)
    with open(os.path.join(OUT, "scan_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

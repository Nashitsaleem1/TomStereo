#!/usr/bin/env python3
"""Turn the person scan into a review page, and the reviewed choices into the removal list.

  python make_person_review.py build [MIN_CONF]
      Frames in results/person_scan.csv with a person box at conf >= MIN_CONF (default 0.10) are grouped into
      events (same data stream, less than 2 h apart). Writes person_review/img/*.jpg (648 x 486, boxes drawn) and
      person_review/review.js for person_review/index.html. Each frame is pre-marked "person" when its best box has
      conf >= 0.50 and "check" otherwise; the reviewer confirms or changes every mark and exports person_review.json.

  python make_person_review.py finalize [person_review.json]
      Writes results/person_frames.csv: every frame confirmed to show a person, plus the other camera's frame of the
      same stereo pair (from pairs.csv / autumn_pairs.csv), since the release drops whole pairs, plus the pairs marked
      "person" in the figure picker (results/person_frames_picker.csv).
"""
import csv
import datetime as dt
import hashlib
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

REV = os.path.normpath(os.path.join(C.RES_DIR, "..", "person_review"))
SCAN = os.path.join(C.RES_DIR, "person_scan.csv")
W, H = 648, 486


def fid(r):
    return f'{r["camera"]}_{r["time"].replace("-", "").replace(":", "").replace(" ", "_")}_{hashlib.md5(r["path"].encode()).hexdigest()[:6]}'


def stream(r):
    return "dec_mar" if r["time"] < "2026-06" else "autumn"


def build(min_conf):
    rows = [r for r in csv.DictReader(open(SCAN, encoding="utf-8")) if float(r["max_conf"]) >= min_conf]
    rows.sort(key=lambda r: (stream(r), r["time"], r["camera"]))
    os.makedirs(os.path.join(REV, "img"), exist_ok=True)
    for f in os.listdir(os.path.join(REV, "img")):
        os.remove(os.path.join(REV, "img", f))
    items, ev, last = [], 0, None
    for r in rows:
        t = dt.datetime.fromisoformat(r["time"])
        if last is None or stream(r) != stream(last[0]) or (t - last[1]).total_seconds() > 7200:
            ev += 1
        last = (r, t)
        im = cv2.resize(cv2.imread(r["path"]), (W, H), interpolation=cv2.INTER_AREA)
        for x, y, w, h, c in json.loads(r["boxes"]):
            p0, p1 = (int(x * W), int(y * H)), (int((x + w) * W), int((y + h) * H))
            cv2.rectangle(im, p0, p1, (0, 0, 255), 2)
            cv2.putText(im, f"{c:.2f}", (p0[0], max(12, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        i = fid(r)
        cv2.imwrite(os.path.join(REV, "img", i + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        items.append(dict(id=i, event=ev, stream=stream(r), camera=r["camera"], time=r["time"], path=r["path"],
                          max_conf=float(r["max_conf"]), pre="person" if float(r["max_conf"]) >= 0.5 else "check"))
    with open(os.path.join(REV, "review.js"), "w", encoding="utf-8") as fh:
        fh.write("// written by scripts/make_person_review.py build\nconst FLAGGED = " + json.dumps(items, indent=1) + ";\n")
    total = sum(1 for _ in csv.DictReader(open(SCAN, encoding="utf-8")))
    print(f"{total} frames scanned; {len(items)} flagged at conf >= {min_conf} in {ev} events; "
          f"{sum(i['pre'] == 'person' for i in items)} pre-marked person (conf >= 0.5)")


def partners():
    m = {}
    for name in ("pairs.csv", "autumn_pairs.csv"):
        for p in csv.DictReader(open(os.path.join(C.RES_DIR, name), encoding="utf-8")):
            m[p["left_path"]] = p["right_path"]
            m[p["right_path"]] = p["left_path"]
    return m


def finalize(path):
    data = json.load(open(path, encoding="utf-8"))
    marks = data["marks"]
    reason = data.get("reason", "person in view")   # a review may give one reason for all its "person" marks
    flagged = {}
    js = open(os.path.join(REV, "review.js"), encoding="utf-8").read()
    for it in json.loads(js[js.index("["):js.rindex("]") + 1]):
        flagged[it["id"]] = it
    unreviewed = [i for i in flagged if marks.get(i) not in ("person", "none")]
    if unreviewed:
        sys.exit(f"{len(unreviewed)} flagged frames are not reviewed yet (still 'check'); finish them first")
    pm = partners()
    out = {}
    for i, it in flagged.items():
        if marks[i] == "person":
            out[it["path"]] = (reason, it["time"])
            other = pm.get(it["path"])
            if other and other not in out:
                out[other] = ("other frame of a pair with a person", it["time"])
    picker = os.path.join(C.RES_DIR, "person_frames_picker.csv")   # pairs marked "person" in the figure picker
    if os.path.exists(picker):
        for r in csv.DictReader(open(picker, encoding="utf-8")):
            for side in ("left_path", "right_path"):
                out.setdefault(r[side], ("marked person in the figure picker", r["left_time"]))
    with open(os.path.join(C.RES_DIR, "person_frames.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "reason", "time"])
        for p, (why, t) in sorted(out.items(), key=lambda kv: kv[1][1]):
            w.writerow([p, why, t])
    n = sum(1 for v in out.values() if v[0] != "other frame of a pair with a person")
    print(f"{n} frames with a person; {len(out)} frames to remove with their pair partners -> results/person_frames.csv")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "finalize":
        finalize(sys.argv[2] if len(sys.argv) > 2 else os.path.join(REV, "person_review.json"))
    else:
        build(float(sys.argv[2]) if len(sys.argv) > 2 else 0.10)

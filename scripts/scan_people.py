#!/usr/bin/env python3
"""Find frames with people in view, so they can be removed from the public release (decided 7 Dec 2026).

Runs the general COCO detector YOLO11n (models/yolo11n.pt, Ultralytics release v8.3.0, SHA-256 0ebbc80d...44ee1) on
every usable frame of both cameras: Dec-Mar (results/frames.csv, using the backup copy where the original is
damaged) and autumn 2026 (results/autumn_frames.csv). Only the "person" class, at a low threshold (conf >= 0.10) so
that few people are missed; the flagged frames are then checked by eye (make_person_review.py), and the confirmed
list decides what is removed.

Writes results/person_scan.csv: one row per frame (also frames with no detection, as a record of coverage) with the
number of person boxes (-1 if unreadable; the 22 frames first recorded as unreadable were rescanned at full size on 7 Dec, none with a person), the highest confidence and the boxes (x, y, w, h as fractions of the image). Resumable: frames
already in the file are skipped.

Usage: python scan_people.py
"""
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

WEIGHTS = os.path.normpath(os.path.join(C.RES_DIR, "..", "models", "yolo11n.pt"))
IMGSZ, CONF, BATCH = 1280, 0.10, 16
OUT = os.path.join(C.RES_DIR, "person_scan.csv")
FIELDS = ["source", "camera", "time", "path", "n_person", "max_conf", "boxes"]


def frames():
    rows = []
    for p in csv.DictReader(open(os.path.join(C.RES_DIR, "frames.csv"), encoding="utf-8")):
        path = p["path"] if p["usable"] == "1" else p.get("usable_copy", "")
        if path:
            rows.append(dict(source=p["source"], camera=p["camera"], time=p["time"], path=path))
    for p in csv.DictReader(open(os.path.join(C.RES_DIR, "autumn_frames.csv"), encoding="utf-8")):
        if p["status"] == "ok":
            rows.append(dict(source=p["source"], camera=p["camera"], time=p["time"], path=p["path"]))
    return rows


_imread = cv2.imread   # kept before ultralytics is imported: it replaces cv2.imread with an imdecode version


def read(path):
    # OpenCV's own reader decodes frames that lack the JPEG end marker (PIL and imdecode refuse some of them).
    # Half size is enough at imgsz 1280; 22 Dec-Mar frames decode only at full size, so fall back to that.
    im = _imread(path, cv2.IMREAD_REDUCED_COLOR_2)
    return im if im is not None else _imread(path)


def main():
    todo = frames()
    done = set()
    if os.path.exists(OUT):
        done = {r["path"] for r in csv.DictReader(open(OUT, encoding="utf-8"))}
    todo = [f for f in todo if f["path"] not in done]
    print(f"{len(todo)} frames to scan ({len(done)} already done)", flush=True)
    if not todo:
        return

    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    new = not os.path.exists(OUT)
    pool = ThreadPoolExecutor(6)
    t0 = time.time()
    with open(OUT, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            ims = list(pool.map(read, [f["path"] for f in chunk]))
            ok = [(f, im) for f, im in zip(chunk, ims) if im is not None]
            for f, im in zip(chunk, ims):
                if im is None:
                    w.writerow(dict(f, n_person=-1, max_conf=-1, boxes="unreadable"))
            res = model.predict([im for _, im in ok], imgsz=IMGSZ, conf=CONF, classes=[0], half=True,
                                verbose=False) if ok else []
            for (f, _), r in zip(ok, res):
                h, wd = r.orig_shape
                xyxy = r.boxes.xyxy.cpu().numpy()
                cf = r.boxes.conf.cpu().numpy()
                boxes = [[round(float(b[0]) / wd, 4), round(float(b[1]) / h, 4), round(float(b[2] - b[0]) / wd, 4),
                          round(float(b[3] - b[1]) / h, 4), round(float(c), 3)] for b, c in zip(xyxy, cf)]
                w.writerow(dict(f, n_person=len(boxes), max_conf=round(float(cf.max()), 3) if len(cf) else 0,
                                boxes=json.dumps(boxes)))
            fh.flush()
            if (i // BATCH) % 50 == 0:
                n = i + len(chunk)
                print(f"{n}/{len(todo)}  {n / (time.time() - t0):.1f} frames/s", flush=True)
    print("done", OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Second, independent privacy scan of every RELEASED image (both cameras), after the first scan (scan_people.py).

The first scan used YOLO11n at 1280 px, conf >= 0.10, and its 173 flagged frames were removed after review. This
pass estimates what it missed with two different detectors:
  - YOLO11s (larger model; collaborations/nashit-zehra/yolo11s.pt, Ultralytics COCO weights), person class,
    full-width input (imgsz 2592), conf >= 0.05;
  - OpenCV's Haar face cascades (frontal alt2 and profile, shipped with OpenCV; no download), on the image at quarter
    size, scaleFactor 1.15, minNeighbors 6, minimum face 14 px at that size (56 px at full size; a face 1-5 m from the
    camera is about 75-380 px). Run in 5 worker processes next to the detector.
Every frame with a person box >= 0.15 or any face box is a candidate; candidates are grouped into events (same camera
period, within 30 min) and put on contact sheets (make_person_review2 in this file) for review by eye.

Writes results/person_scan2.csv (one row per released image: yolo_n, yolo_max, yolo_boxes, face_n, face_boxes, as
fractions of the image) and results/person_review2/sheet_*.jpg. Resumable.
Usage: python scan_people2.py            (scan)
       python scan_people2.py sheets     (contact sheets of the candidates)
"""
import csv
import json
import os
import sys
import threading
import queue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402  (keeps OpenCV's imread before ultralytics is imported)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

W_YOLO = r"E:\Masters AI GTU\Thesis\collaborations\nashit-zehra\yolo11s.pt"
OUT = os.path.join(B.RES, "person_scan2.csv")
SHEETS = os.path.join(B.RES, "person_review2")
FIELDS = ["period", "cam", "time", "path", "yolo_n", "yolo_max", "yolo_boxes", "face_n", "face_boxes"]
CONF, IMGSZ = 0.05, 2592


def images():
    out = []
    for r in B.release_pairs():
        for role in ("left", "right"):
            out.append(dict(period=r["period"], cam=role, time=r["left_time"], path=r[role + "_path"]))
    seen, uniq = set(), []
    for o in out:
        if o["path"] not in seen:
            seen.add(o["path"]); uniq.append(o)
    return uniq


_CASC = None


def face_job(path):
    """Worker: read the image itself, return the face boxes (None if unreadable)."""
    global _CASC
    if _CASC is None:
        _CASC = [cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, n))
                 for n in ("haarcascade_frontalface_alt2.xml", "haarcascade_profileface.xml")]
    img = B._imread(path)
    return None if img is None else faces(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), _CASC)


def faces(gray, casc):
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    box = []
    for c in casc:
        for (x, y, bw, bh) in c.detectMultiScale(small, scaleFactor=1.15, minNeighbors=6, minSize=(14, 14)):
            box.append([round(x / w, 4), round(y / h, 4), round(bw / w, 4), round(bh / h, 4)])
    return box


def scan():
    from ultralytics import YOLO
    todo = images()
    done = set()
    if os.path.exists(OUT):
        done = {r["path"] for r in csv.DictReader(open(OUT, encoding="utf-8"))}
    todo = [t for t in todo if t["path"] not in done]
    print(len(todo), "images to scan", flush=True)
    model = YOLO(W_YOLO)
    import multiprocessing as mp
    pool = mp.Pool(5)
    face_it = pool.imap(face_job, [t["path"] for t in todo], chunksize=4)
    q = queue.Queue(maxsize=16)

    def reader():
        for t in todo:
            q.put((t, B._imread(t["path"])))
    threading.Thread(target=reader, daemon=True).start()
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for n in range(1, len(todo) + 1):
        t, img = q.get()
        fb = next(face_it)
        if img is None:
            w.writerow(dict(t, yolo_n=-1, yolo_max="", yolo_boxes="", face_n=-1, face_boxes=""))
            continue
        h, wd = img.shape[:2]
        res = model.predict(img, classes=[0], conf=CONF, imgsz=IMGSZ, verbose=False)[0]
        bx = [[round(float(a) / wd, 4), round(float(b) / h, 4), round(float(c - a) / wd, 4), round(float(d - b) / h, 4),
               round(float(s), 3)] for (a, b, c, d), s in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist())]
        fb = fb or []
        w.writerow(dict(t, yolo_n=len(bx), yolo_max=max([b[4] for b in bx], default=0), yolo_boxes=json.dumps(bx),
                        face_n=len(fb), face_boxes=json.dumps(fb)))
        if n % 500 == 0:
            f.flush()
            print(n, "done", flush=True)
    pool.close()
    f.close()
    print("scan finished", flush=True)


def sheets(yolo_min=0.15):
    """Contact sheets: one tile per candidate box (crop with margin), labelled; up to 48 tiles per sheet."""
    os.makedirs(SHEETS, exist_ok=True)
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    tiles = []
    for r in rows:
        for b in json.loads(r["yolo_boxes"] or "[]"):
            if b[4] >= yolo_min:
                tiles.append((r, b[:4], f"P {b[4]:.2f}"))
        for b in json.loads(r["face_boxes"] or "[]"):
            tiles.append((r, b, "F"))
    print(len(tiles), "candidate boxes in", len({t[0]['path'] for t in tiles}), "images")
    T = 200
    for s in range(0, len(tiles), 48):
        sheet = np.full((6 * (T + 18), 8 * T, 3), 255, np.uint8)
        for k, (r, (x, y, bw, bh), lab) in enumerate(tiles[s:s + 48]):
            img = B._imread(r["path"])
            if img is None:
                continue
            H, W = img.shape[:2]
            cxp, cyp, side = (x + bw / 2) * W, (y + bh / 2) * H, max(bw * W, bh * H) * 1.6 + 40
            x0, y0 = int(max(0, cxp - side / 2)), int(max(0, cyp - side / 2))
            crop = img[y0:int(min(H, y0 + side)), x0:int(min(W, x0 + side))]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (T, T))
            i, j = divmod(k, 8)
            sheet[i * (T + 18):i * (T + 18) + T, j * T:(j + 1) * T] = crop
            cv2.putText(sheet, f"{k + s} {lab} {r['time'][5:16]} {r['cam'][0]}", (j * T + 2, i * (T + 18) + T + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        cv2.imwrite(os.path.join(SHEETS, f"sheet_{s // 48:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump([dict(i=i, path=t[0]["path"], time=t[0]["time"], cam=t[0]["cam"], period=t[0]["period"], box=t[1],
                    label=t[2]) for i, t in enumerate(tiles)],
              open(os.path.join(SHEETS, "tiles.json"), "w"), indent=0)


if __name__ == "__main__":
    sheets() if sys.argv[1:] == ["sheets"] else scan()

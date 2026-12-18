#!/usr/bin/env python3
"""Stage B: the ripeness detector on every released pair, both cameras, after rectification.

Detector: the YOLOv10s 3-class model of the conference paper (best.pt next to tomato_measure_auto.py), with the
tool's own settings: imgsz 1920, conf 0.10, NMS IoU 0.45, then its extra de-duplication pass (IoU 0.55).
Boxes are in rectified image coordinates, so stage C can use the left boxes directly and the right boxes can be
compared with the left ones row for row.

Writes results/baselines/detections.csv (one row per box) and pairs_done.csv (one row per pair, also pairs with no
fruit). Resumable: pairs already in pairs_done.csv are skipped.
"""
import csv
import os
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402  (keeps cv2.imread before ultralytics is imported)

FIELDS = ["key", "period", "left_time", "cam", "det", "cls", "conf", "x0", "y0", "x1", "y1"]
PFIELDS = ["key", "period", "left_time", "n_left", "n_right", "ok"]


def main():
    pairs = B.release_pairs()
    done_f = os.path.join(B.OUT, "pairs_done.csv")
    det_f = os.path.join(B.OUT, "detections.csv")
    done = {r["key"] for r in csv.DictReader(open(done_f, encoding="utf-8"))} if os.path.exists(done_f) else set()
    todo = [r for r in pairs if B.key(r) not in done]
    if os.environ.get("LIMIT"):
        todo = todo[:int(os.environ["LIMIT"])]
    print(f"{len(pairs)} release pairs, {len(todo)} to do", flush=True)
    tm = B.tool()
    model = tm.load_model(B.YOLO_WEIGHTS)

    q = queue.Queue(maxsize=8)

    def reader(chunk):
        rect = B.Rectifier()
        for r in chunk:
            q.put((r, *rect.rectify(r)))
        q.put(None)

    n_threads = 4
    # interleave, so the threads read neighbouring files (less disk seeking) and share the same period
    blocks = [todo[i::n_threads] for i in range(n_threads)]
    for b in blocks:
        threading.Thread(target=reader, args=(b,), daemon=True).start()

    new_det = not os.path.exists(det_f)
    fd = open(det_f, "a", newline="", encoding="utf-8")
    fp = open(done_f, "a", newline="", encoding="utf-8")
    wd, wp = csv.DictWriter(fd, FIELDS), csv.DictWriter(fp, PFIELDS)
    if new_det:
        wd.writeheader()
    if not done:
        wp.writeheader()
    finished, t0, n = 0, time.time(), 0
    while finished < n_threads:
        item = q.get()
        if item is None:
            finished += 1
            continue
        r, L, R = item
        k = B.key(r)
        if L is None:
            wp.writerow(dict(key=k, period=r["period"], left_time=r["left_time"], n_left="", n_right="", ok=0))
            continue
        counts = {}
        for cam, img in (("L", L), ("R", R)):
            dets = tm.detect_tomatoes(model, img)
            counts[cam] = len(dets)
            for i, d in enumerate(dets):
                x0, y0, x1, y1 = d["box"]
                wd.writerow(dict(key=k, period=r["period"], left_time=r["left_time"], cam=cam, det=i,
                                 cls=d["cls_name"], conf=round(d["det_conf"], 4), x0=round(x0, 1), y0=round(y0, 1),
                                 x1=round(x1, 1), y1=round(y1, 1)))
        wp.writerow(dict(key=k, period=r["period"], left_time=r["left_time"], n_left=counts["L"],
                         n_right=counts["R"], ok=1))
        n += 1
        if n % 100 == 0:
            fd.flush(); fp.flush()
            el = time.time() - t0
            print(f"{n}/{len(todo)}  {el/n:.2f} s/pair  eta {(len(todo)-n)*el/n/60:.0f} min", flush=True)
    fd.close(); fp.close()
    print("done", n, f"{(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

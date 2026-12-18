#!/usr/bin/env python3
"""Find when the camera rig moved, so labelling batches and calibrations never span a move.

    python scripts/find_camera_moves.py

Method: the left image of consecutive frames is reduced to 1/4 size, ORB features are matched, and a similarity
transform (shift, rotation, scale) is fitted with RANSAC. When the camera did not move, the static background
(wall tiles, the black board, the frame) gives a transform close to the identity even when leaves move or the light
changes. A move shows as a shift of more than MOVE_PX pixels (full resolution) or a scale change of more than 2 %.
Only daytime frames (09:00-16:59) are compared, each with the previous daytime frame, so a move at night is found
at the next morning (its exact time is then narrowed down with the night frames in between).

Outputs in results/: camera_moves.csv (one row per move), camera_periods.csv (the stretches between moves),
camera_moves_sheet.jpg (before/after thumbnails of each move, to check by eye).
"""
import csv
import datetime as dt
import math
import os

import cv2
import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
SOURCES = [("dec_mar", "pairs.csv"), ("oct_week", "autumn_pairs.csv"), ("autumn", "autumn_pairs.csv")]
SCALE = 0.25
MOVE_PX = 25          # full-resolution pixels
MOVE_ZOOM = 0.02
orb = cv2.ORB_create(1500)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
_cache = {}


def feats(path):
    if path not in _cache:
        im = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)
        im = cv2.createCLAHE(2.0, (8, 8)).apply(im)
        _cache[path] = orb.detectAndCompute(im, None)
    return _cache[path]


def motion(pa, pb):
    """(shift in full-res px, scale, inlier count) of b relative to a; None if it cannot be estimated."""
    ka, da = feats(pa)
    kb, db = feats(pb)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    m = bf.match(da, db)
    if len(m) < 20:
        return None
    A = np.float32([ka[x.queryIdx].pt for x in m])
    B = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return None
    s = math.hypot(M[0, 0], M[1, 0])
    h, w = 1944 * SCALE, 2592 * SCALE
    c = np.array([w / 2, h / 2])
    moved_centre = M[:, :2] @ c + M[:, 2] - c          # how far the image centre moved
    return float(np.hypot(*moved_centre)) / SCALE, s, int(inl.sum())


def is_move(mo):
    return mo is not None and mo[2] >= 25 and (mo[0] > MOVE_PX or abs(mo[1] - 1) > MOVE_ZOOM)


def rows_for(source, file):
    out = []
    for r in csv.DictReader(open(os.path.join(RES, file), encoding="utf-8")):
        if file != "pairs.csv" and r["source"] != source:
            continue
        if r["left_intact"] == "1":
            out.append((dt.datetime.fromisoformat(r["left_time"]), r["left_path"]))
    return sorted(out)


def main():
    moves, periods, sheet = [], [], []
    for source, file in SOURCES:
        rows = rows_for(source, file)
        day = [i for i, (t, _) in enumerate(rows) if 9 <= t.hour < 17]
        found = []
        for a, b in zip(day, day[1:]):
            mo = motion(rows[a][1], rows[b][1])
            if not is_move(mo):
                continue
            # confirm it stays: the frame after b must agree with b, and differ from a
            nxt = next((d for d in day if d > b), None)
            if nxt is not None:
                still = motion(rows[b][1], rows[nxt][1])
                if is_move(still):        # b itself is the odd one (a person, a gust): not a lasting move
                    continue
            # narrow down with the frames in between (night): last frame that still matches a
            last_same = a
            for k in range(a + 1, b):
                if is_move(motion(rows[a][1], rows[k][1])):
                    break
                last_same = k
            found.append((last_same, last_same + 1, mo))
        for i0, i1, mo in found:
            moves.append(dict(source=source, last_before=rows[i0][0], first_after=rows[i1][0],
                              shift_px=round(mo[0]), scale=round(mo[1], 3), inliers=mo[2]))
            sheet.append((source, rows[i0], rows[i1], mo))
        starts = [rows[0][0]] + [rows[i1][0] for _, i1, _ in found]
        for k, s in enumerate(starts):
            periods.append(dict(source=source, period=f"{source}_p{k + 1}", starts=s,
                                ends=(rows[found[k][0]][0] if k < len(found) else rows[-1][0])))
        print(f"{source}: {len(day)} daytime frames, {len(found)} moves: " +
              "; ".join(f"{rows[i1][0]:%Y-%m-%d %H:%M} (shift {mo[0]:.0f} px, scale {mo[1]:.3f})" for _, i1, mo in found))
        _cache.clear()
    with open(os.path.join(RES, "camera_moves.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["source", "last_before", "first_after", "shift_px", "scale", "inliers"])
        w.writeheader(); w.writerows(moves)
    with open(os.path.join(RES, "camera_periods.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["source", "period", "starts", "ends"]); w.writeheader(); w.writerows(periods)
    if sheet:
        W, H = 280, 210
        img = np.full(((H + 18) * len(sheet), W * 2, 3), 255, np.uint8)
        for k, (src, a, b, mo) in enumerate(sheet):
            for j, (t, p) in enumerate((a, b)):
                im = cv2.resize(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_8), (W, H))
                img[k * (H + 18) + 18:(k + 1) * (H + 18), j * W:(j + 1) * W] = im
                cv2.putText(img, f"{src} {'before' if j == 0 else 'after'} {t:%d %b %H:%M}" +
                            (f"  shift {mo[0]:.0f}px x{mo[1]:.2f}" if j else ""), (j * W + 4, k * (H + 18) + 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        cv2.imwrite(os.path.join(RES, "camera_moves_sheet.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main()

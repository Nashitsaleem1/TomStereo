#!/usr/bin/env python3
"""Random visual check of released images for people (14 Dec 2026), after the two detector screens.

320 released images drawn at random (numpy seed 20261214, without replacement) are put on contact sheets of
4 x 4 tiles of 400 x 300 px (results/person_sample/sheet_*.jpg; list in sample.csv) and looked at by eye.
With 0 people found in n images, the 95 % upper bound on the share of images with a missed person is 3/n
(rule of three).
"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402
import cv2  # noqa: E402

N, SEED = 320, 20261214
out = os.path.join(B.RES, "person_sample")
os.makedirs(out, exist_ok=True)
imgs = sorted({r[k] for r in B.release_pairs() for k in ("left_path", "right_path")})
pick = [imgs[i] for i in np.random.default_rng(SEED).choice(len(imgs), N, replace=False)]
with open(os.path.join(out, "sample.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["i", "path"]); w.writerows(enumerate(pick))
for s in range(0, N, 16):
    sheet = np.full((4 * 300, 4 * 400, 3), 255, np.uint8)
    for k, p in enumerate(pick[s:s + 16]):
        im = cv2.resize(B._imread(p), (400, 300), interpolation=cv2.INTER_AREA)
        cv2.putText(im, str(s + k), (4, 20), 0, 0.6, (0, 0, 255), 2)
        i, j = divmod(k, 4)
        sheet[i * 300:(i + 1) * 300, j * 400:(j + 1) * 400] = im
    cv2.imwrite(os.path.join(out, f"sheet_{s // 16:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
print("wrote", N // 16, "sheets to", out)

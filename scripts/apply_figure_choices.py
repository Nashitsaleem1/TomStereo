#!/usr/bin/env python3
"""Apply the choices made in figure_picker/index.html to the full-size frames.

Reads figure_choices.json (exported from the picker; looked for in figure_picker/ and then in the Downloads folder)
and writes:
  - figures/selected/<id>_L.png and _R.png for every pair marked "use" (also "maybe" with --maybe), at full size,
    with the brightness, contrast and saturation chosen in the picker (same formula as the page);
  - results/person_frames_picker.csv: the pairs marked "person" in the picker; make_person_review.py finalize
    adds them to the removal list;
  - figures/selected/choices_used.json: a copy of the choices, so the adjustment of every figure is on record.

The adjustment is a plain global tone change (no local edits). State it in the figure captions or Methods, as
Scientific Data asks images to follow the Nature image-integrity policy.

Usage: python apply_figure_choices.py [path/to/figure_choices.json] [--maybe]
"""
import csv
import json
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_common as C  # noqa: E402

PICKER = os.path.normpath(os.path.join(C.RES_DIR, "..", "figure_picker"))
SEL = os.path.join(C.FIG_DIR, "selected")


def adjust(bgr, brightness, contrast, saturation):
    """Same as adjust() in index.html. Uint8ClampedArray rounds half to even, as np.rint does."""
    x = np.arange(256, dtype=np.float64)
    lut = np.clip(np.rint((x * (1 + brightness / 100) - 128) * (contrast / 100) + 128), 0, 255).astype(np.uint8)
    im = lut[bgr]
    s = saturation / 100
    if s == 1:
        return im
    f = im.astype(np.float64)
    grey = 0.299 * f[..., 2] + 0.587 * f[..., 1] + 0.114 * f[..., 0]
    out = grey[..., None] + (f - grey[..., None]) * s
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def find_choices(args):
    for a in args:
        if a.endswith(".json"):
            return a
    for d in (PICKER, os.path.join(os.path.expanduser("~"), "Downloads")):
        p = os.path.join(d, "figure_choices.json")
        if os.path.exists(p):
            return p
    sys.exit("figure_choices.json not found; pass its path")


def main(args):
    path = find_choices(args)
    data = json.load(open(path, encoding="utf-8"))
    ch = data["choices"]
    wanted = {"use", "maybe"} if "--maybe" in args else {"use"}
    os.makedirs(SEL, exist_ok=True)
    n = 0
    for cid, v in sorted(ch.items()):
        if v["status"] not in wanted:
            continue
        for side in ("left", "right"):
            im = cv2.imread(v[f"{side}_path"])
            im = adjust(im, v["brightness"], v["contrast"], v["saturation"])
            cv2.imwrite(os.path.join(SEL, f"{cid}_{side[0].upper()}.png"), im)
        n += 1
        print(f"{cid}  {v['status']:5s}  b={v['brightness']:+d}% c={v['contrast']}% s={v['saturation']}%  {v['note']}")
    shutil.copy(path, os.path.join(SEL, "choices_used.json"))

    people = [(cid, v) for cid, v in sorted(ch.items()) if v["status"] == "person"]
    with open(os.path.join(C.RES_DIR, "person_frames_picker.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "left_time", "left_path", "right_path", "note"])
        for cid, v in people:
            w.writerow([cid, v["left_time"], v["left_path"], v["right_path"], v["note"]])
    print(f"read {path}\nwrote {n} pairs to {SEL}; {len(people)} pairs with a person -> results/person_frames_picker.csv")


if __name__ == "__main__":
    main(sys.argv[1:])

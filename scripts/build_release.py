#!/usr/bin/env python3
"""Build the deposit folder (Data Records layout of the paper) from the working files.

    TomStereo/
      README.md, LICENSE                       (README written here as a draft; LICENSE = CC BY 4.0 notice)
      images/<period>/{left,right}/<original name>.jpg       (only with --images; 13,244 files, about 17.7 GB)
  With --zip the upload set goes to OUT_DIR_zenodo instead of loose images: images_<period>.zip (24, stored without
  compression), tables_and_calibration.zip, README.md, LICENSE, SHA256SUMS (a Zenodo record takes at most 100 files).
      metadata/pairs.csv, camera_periods.csv, removed_frames.csv
      calibration/<period>.npz, calibration_table.csv
      model_outputs/detections.csv, sizes.csv, tracks.csv, board_stereo.csv
      SHA256SUMS                               (one line per file, sha256sum format)

Licence split (decided 14 Dec 2026): everything in the deposit is CC BY 4.0, so outputs of models whose licences do
not clearly allow that are NOT deposited: Depth Anything V2 Large (CC BY-NC 4.0), Depth Pro (Apple research licence)
and FoundationStereo (NVIDIA non-commercial). That drops mono_fruit.csv (single-view comparison) and the
FoundationStereo rows of board_stereo.csv. They can be regenerated from the released images with stage_e_mono.py and
stage_d_board.py and each model's own weights. Kept: the fruit detector, the sizing tool, OpenCV SGBM and
RAFT-Stereo (MIT) outputs.

Usage: python build_release.py OUT_DIR [--images] [--zip]
"""
import csv
import hashlib
import os
import shutil
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as B  # noqa: E402

RES = B.RES
NPZ_KEYS = ["K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "P2_tri", "Q", "image_size", "left_cam",
            "baseline_mm", "disparity_offset_px", "scale_source", "scale_note"]
RESTRICTED_METHODS = ("FoundationStereo",)


def session(period):
    return period.rsplit("_p", 1)[0]


def write(path, fields, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def read(name, folder=None):
    return list(csv.DictReader(open(os.path.join(folder or B.OUT, name), encoding="utf-8")))


def stamp(path):
    """'cam1_3523_2026-03-12_16-03-09_s1.jpg' -> '2026-03-12 16:03:09'."""
    p = os.path.splitext(os.path.basename(path))[0].split("_")
    return f"{p[2]} {p[3].replace('-', ':')}"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as g:
        for chunk in iter(lambda: g.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(out, images, zipped=False):
    pairs = B.release_pairs()
    keyof = {B.key(r): r for r in pairs}
    # ---------------- metadata/pairs.csv
    rows = []
    for r in pairs:
        lt, rt = r["left_time"], stamp(r["right_path"])
        lag = (np.datetime64(rt.replace(" ", "T")) - np.datetime64(lt.replace(" ", "T"))).astype(int)
        rows.append(dict(pair_id=B.key(r), session=session(r["period"]), period=r["period"],
                         left_file=os.path.basename(r["left_path"]), right_file=os.path.basename(r["right_path"]),
                         left_cam=r["left_cam"], left_time=lt, right_time=rt, lag_s=int(lag), shot=r["shot"],
                         washed_out=r["washed_out"], night=int(not (7 <= r["hour"] < 17)),
                         calib_file=f"calibration/{r['period']}.npz",
                         row_shift_px=r["row_shift_px"] if r["row_source"] != "none" else "",
                         row_roll_px_per_1000px=r["row_roll_px_per_1000px"] if r["row_source"] != "none" else "",
                         row_source=r["row_source"]))
    write(os.path.join(out, "metadata", "pairs.csv"),
          ["pair_id", "session", "period", "left_file", "right_file", "left_cam", "left_time", "right_time", "lag_s",
           "shot", "washed_out", "night", "calib_file", "row_shift_px", "row_roll_px_per_1000px", "row_source"], rows)
    assert len({x["pair_id"] for x in rows}) == len(rows)
    # ---------------- metadata/camera_periods.csv (first and last released pair, both inclusive)
    per = {}
    for r in pairs:
        p = per.setdefault(r["period"], [r["left_time"], r["left_time"]])
        p[0], p[1] = min(p[0], r["left_time"]), max(p[1], r["left_time"])
    order = [x["period"] for x in read("table3_calibration.csv", B.CAL)]
    cp = [dict(period=p, session=session(p), start=per[p][0], end=per[p][1]) for p in order]
    for a, b in zip(cp, cp[1:]):
        assert a["session"] != b["session"] or a["end"] < b["start"], (a, b)
    write(os.path.join(out, "metadata", "camera_periods.csv"), ["period", "session", "start", "end"], cp)
    # ---------------- metadata/removed_frames.csv
    rem = []
    for r in read("person_frames.csv", RES):
        n = os.path.basename(r["path"])
        src = None if "\\Thesis\\nashit_cam" in r["path"] else "dec_mar"   # Oct week and autumn rigs
        t = stamp(n)
        if src is None:
            src = "oct_week" if t < "2026-10-26" else "autumn"
        rem.append(dict(camera=n[:4], time=t, session=src,
                        reason="person in view or overexposed" if r["reason"].startswith("person")
                        else "partner of a removed frame"))
    rem.sort(key=lambda x: (x["time"], x["camera"]))
    write(os.path.join(out, "metadata", "removed_frames.csv"), ["camera", "time", "session", "reason"], rem)
    # ---------------- calibration
    raw = {r["period"]: r["raw_med"] for r in read("period_fit.csv", B.CAL) if r["chosen"] == "1"}
    tab = []
    for r in read("table3_calibration.csv", B.CAL):
        p = r["period"]
        z = dict(np.load(os.path.join(B.CAL, "final", p + ".npz"), allow_pickle=True))
        z.setdefault("P2_tri", z["P2"])
        os.makedirs(os.path.join(out, "calibration"), exist_ok=True)
        np.savez(os.path.join(out, "calibration", p + ".npz"), **{k: z[k] for k in NPZ_KEYS if k in z})
        tab.append(dict(period=p, start=per[p][0], end=per[p][1], left_cam=r["left_cam"], lens=r["lens"],
                        raw_row_px=raw.get(p, ""), test_half_row_med_px=r["held_out_row_px"],
                        test_half_row_p90_px=r["held_out_row_p90"], board_pairs=r["board_pairs"],
                        board_corner_row_px=r["board_row_px"],
                        board_square_before_scale_mm=r["board_square_before_scale_mm"],
                        scale_source=r["scale_source"], baseline_mm=r["baseline_mm"],
                        disparity_offset_px=r["disparity_offset_px"], scale_note=r["scale_note"], note=r["note"]))
    write(os.path.join(out, "calibration", "calibration_table.csv"), list(tab[0]), tab)
    # ---------------- model outputs (released pairs only)
    mo = os.path.join(out, "model_outputs")
    det = [r for r in read("detections.csv") if r["key"] in keyof]
    write(os.path.join(mo, "detections.csv"), list(det[0]), det)
    siz = [r for r in read("sizes.csv") if r["key"] in keyof]
    for r in siz:
        if r["reliability"] in ("bad", "no-stereo"):
            r["diameter_mm"] = ""
    write(os.path.join(mo, "sizes.csv"), list(siz[0]), siz)
    trk = [r for r in read("tracks.csv") if r["key"] in keyof]
    write(os.path.join(mo, "tracks.csv"), list(trk[0]), trk)
    bs = [r for r in read("board_stereo.csv") if not r["method"].startswith(RESTRICTED_METHODS)]
    bs = [{("when_19_05" if k == "when" else k): v for k, v in r.items()} for r in bs]
    f = list(bs[0])
    write(os.path.join(mo, "board_stereo.csv"), f, bs)
    # ---------------- images
    if images:
        for r in pairs:
            for role in ("left", "right"):
                d = os.path.join(out, "images", r["period"], role)
                os.makedirs(d, exist_ok=True)
                dst = os.path.join(d, os.path.basename(r[role + "_path"]))
                if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(r[role + "_path"]):
                    shutil.copy2(r[role + "_path"], dst)
    # ---------------- README, LICENSE, checksums
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "release_README.md"),
                os.path.join(out, "README.md"))
    with open(os.path.join(out, "LICENSE"), "w", encoding="utf-8") as fh:
        fh.write("Creative Commons Attribution 4.0 International (CC BY 4.0)\n"
                 "https://creativecommons.org/licenses/by/4.0/legalcode\n\n"
                 "Applies to every file in this deposit. Cite the data descriptor (see README.md).\n")
    with open(os.path.join(out, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as fh:
        for root, _, files in os.walk(out):
            for n in sorted(files):
                p = os.path.join(root, n)
                if n == "SHA256SUMS":
                    continue
                fh.write(f"{sha(p)}  {os.path.relpath(p, out).replace(os.sep, '/')}\n")
        loose = [(f"images/{r['period']}/{role}/{os.path.basename(r[role + '_path'])}", r[role + "_path"])
                 for r in pairs for role in ("left", "right")]
        if zipped and not images:                       # the images are only in the archives: hash the originals
            for rel, src in loose:
                fh.write(f"{sha(src)}  {rel}\n")
    if zipped:
        up = out.rstrip("/\\") + "_zenodo"
        os.makedirs(up, exist_ok=True)
        groups = {}
        for rel, src in loose:
            groups.setdefault(f"images_{rel.split('/')[1]}.zip", []).append((rel, src))
        for root, _, files in os.walk(out):
            rel = os.path.relpath(root, out).replace(os.sep, "/")
            if rel.split("/")[0] in ("metadata", "calibration", "model_outputs"):
                groups.setdefault("tables_and_calibration.zip", []).extend(
                    (f"{rel}/{n}", os.path.join(root, n)) for n in sorted(files))
        for name, items in groups.items():
            mode = zipfile.ZIP_DEFLATED if name.startswith("tables") else zipfile.ZIP_STORED
            with zipfile.ZipFile(os.path.join(up, name), "w", mode) as z:
                for rel, src in items:
                    z.write(src, rel)
            print(name, len(items), "files", flush=True)
        for n in ("README.md", "LICENSE", "SHA256SUMS"):
            shutil.copy2(os.path.join(out, n), os.path.join(up, n))
    print("done:", out)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(os.path.abspath(a[0]) if a else os.path.join(RES, "..", "release", "TomStereo"), "--images" in sys.argv,
         "--zip" in sys.argv)

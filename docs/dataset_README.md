# TomStereo: stereo time-lapse images of greenhouse tomato plants

DRAFT README (built by `build_release.py`; fill the items marked TODO before the deposit is published).

## Citation
Nashit, N., Arslan, N., Özden Çiftçi, Y., Gül Şeker, M., Moetesum, M., Muslim, A. & Akgül, Y. S. TomStereo: stereo time-lapse
images of greenhouse tomato plants. Zenodo (2026). https://doi.org/10.5281/zenodo.25363455
The data descriptor (*Scientific Data*) is in preparation; cite it here once published.

## Contents
- 6,622 stereo pairs (13,244 JPEG images, 2592 x 1944 px) from three sessions in one greenhouse compartment:
  `dec_mar` (26 Dec 2025 to 26 Mar 2026), `oct_week` (October 2026) and `autumn` (26 Oct to 25 Nov 2026),
  in 24 camera periods. Nominal interval 30 min in `dec_mar` and `autumn`; about 60 min, then 30 min, in `oct_week`.
  From 2 to 15 Jan 2026 each capture is a burst of up to 3 shots (keep `shot == 1` to drop the repeats); from
  6 Mar 2026 a second capture loop gives two pairs per 30 min. There are no pairs between 5 Feb 06:06 and
  18 Feb 14:27, between 26 Feb 09:14 and 5 Mar 13:11 (2026), and for 67.3 h after 9 Oct 2026 16:00.
- Calibration for each camera period, and a row correction for each pair except the 4 pairs of `autumn_p2`.
- Machine outputs (not ground truth): fruit boxes, fruit diameters, fruit tracks, and a stereo-matcher check on the
  calibration board. No human labels are included.
  - All pixel coordinates are in the RECTIFIED images made by the code below (right image also row-corrected), not
    in the JPEG files.
  - `key` in detections.csv, sizes.csv and tracks.csv equals `pair_id` in pairs.csv. To join boxes use `key` + `det`,
    with `cam == "L"` in detections.csv; sizes.csv and tracks.csv cover the left image only. board_stereo.csv joins
    pairs.csv on `period` + `left_time`.
  - For fruit sizes keep `reliability == "good"` and `diameter_mm` from 10 to 100; the detector also finds wall
    tiles and backdrop, which give larger values. `diameter_mm` is empty for `bad` and `no-stereo`. There is no good
    size before 16 Jan 2026.
  - Units: `_px` pixels, `_m` metres, `_mm` millimetres. `reliability` in sizes.csv: `good` = at least 5 depth samples, `depth_spread_m` (interquartile range of sample depths) at most 0.06 m, mean match score at least 0.70 and no flag; `clipped` = within 8 px of the image edge, keeps its diameter whatever its depth spread (1,956 of the 4,391 clipped boxes have a spread above 0.12 m, so filter on `depth_spread_m`); `marginal` = all other boxes with a diameter. In pairs.csv, `night` = left time before 07:00 or from 17:00 (a clock rule, not a light measurement), and `washed_out` = more than 20% of the pixels of either frame at grey level 250 or above. All columns are described in the data descriptor.

## Read before use
- Clock: the recorded times of the 343 pairs from 26 Dec 2025 to 2 Jan 2026 14:00 are about 91 min behind those of
  the later pairs. Add 91 min before any analysis by time of day (this changes the `night` flag of 39 pairs).
- The images of the 4 pairs of `autumn_p2` are upside down (rotated by about 180 degrees) and have no row correction.
- In `dec_mar` the right image was taken a median of 9 s after the left; 127 pairs on 2-3 Jan 2026 have a lag of
  69-70 s (column `lag_s`).
- Split by date or camera period, not at random: consecutive frames are near-duplicates.
- A person may remain in a small share of images. Please report any to the contact below.

## Folder layout
The images are in one ZIP archive per camera period (`images_<period>.zip`) and the other folders in
`tables_and_calibration.zip`. Extract all archives into one folder to get this layout (`SHA256SUMS` lists the
extracted files):
```
images/<period>/left/<original name>.jpg
images/<period>/right/<original name>.jpg
metadata/pairs.csv              one row per pair (6,622)
metadata/camera_periods.csv     one row per camera period (24)
metadata/removed_frames.csv     frames left out (person in view or overexposed, and their partners): 307
calibration/<period>.npz        OpenCV stereo calibration of the period
calibration/calibration_table.csv
model_outputs/detections.csv, sizes.csv, tracks.csv, board_stereo.csv
SHA256SUMS                      checksum of every extracted file
```
The folders `left` and `right` give the role, not the camera number; `pairs.csv` column `left_cam` gives which
camera (cam0 or cam1) is left. Pair images with `pairs.csv`, never by the counter in the file name.

## Using the calibration
```python
import cv2, numpy as np, pandas as pd
p = pd.read_csv("metadata/pairs.csv").iloc[0]        # any pair
c = np.load(p.calib_file)
left_file = f"images/{p.period}/left/{p.left_file}"
right_file = f"images/{p.period}/right/{p.right_file}"
size = (2592, 1944)
mL = cv2.initUndistortRectifyMap(c["K1"], c["D1"], c["R1"], c["P1"], size, cv2.CV_32FC1)
mR = cv2.initUndistortRectifyMap(c["K2"], c["D2"], c["R2"], c["P2"], size, cv2.CV_32FC1)
L = cv2.remap(cv2.imread(left_file), *mL, cv2.INTER_LINEAR)
R = cv2.remap(cv2.imread(right_file), *mR, cv2.INTER_LINEAR)
# row correction of the pair (pairs.csv): sample the right image at y + a + b * (x + d0 - cx) / 1000
# row_source "none" (4 pairs of autumn_p2): shift and roll are empty, so no correction
a, b = (0.0, 0.0) if p.row_source == "none" else (p.row_shift_px, p.row_roll_px_per_1000px)
f, cx = c["P1"][0, 0], c["P1"][0, 2]
d0 = f * np.linalg.norm(c["T"]) / 1.5 - float(c["disparity_offset_px"])   # rectified disparity at 1.5 m
xs, ys = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
R = cv2.remap(R, xs, ys + (a + b * (xs + d0 - cx) / 1000).astype(np.float32), cv2.INTER_LINEAR)
```
On the rectified pair, depth is Z = f * |T| / (d + doffs) with d = x_left - x_right and
doffs = `disparity_offset_px` (as the `doffs` of the Middlebury 2014 files). `cv2.reprojectImageTo3D(d, c["Q"])`
(d: float32 disparity in pixels; divide the output of OpenCV SGBM by 16) gives the same (Q[3,3] = doffs / |T|).
For `cv2.triangulatePoints` on rectified points use P1 and `P2_tri` (P2 with P2_tri[0,2] = P1[0,2] + doffs). doffs is 0 in `oct_week` and `autumn` and 48.6-68.6 px in `dec_mar`;
leaving it out there makes fruit at 1.1 m look 13-18 % too far away and as much too large.

## Scale
`dec_mar` files: baseline 188.8 mm (fitted on hand-held board images at 0.3-1.0 m, 19 Jan 2026) and a per-period
disparity offset set by the wall board (28 mm squares) or, before 16 Jan 2026 and in dec_mar_p9, transferred from
those periods in proportion to the focal length. `oct_week` and `autumn` files: baseline 156.5 mm from the
21 Oct 2026 board session; not checked within those periods. See `calibration_table.csv`, columns `scale_source`
and `scale_note`.

## Licence
CC BY 4.0 (see LICENSE). Outputs of models with non-commercial or research-only licences (Depth Anything V2 Large,
Depth Pro, FoundationStereo) are not included; the code release regenerates them.

## Code
https://github.com/Nashitsaleem1/TomStereo (MIT licence). Labelling tool: https://github.com/Nashitsaleem1/stereo-fruit-labeller.

## Funding
TÜBİTAK 1071, project 124N905.

## Contact
n.nashit2025@gtu.edu.tr, akgul@gtu.edu.tr

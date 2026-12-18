#!/usr/bin/env python3
"""
Stereo Distance Measurement Tool
==================================
All-in-one Python GUI for stereo calibration validation.

1. Select cam0 + cam1 images via Browse buttons
2. Click "Process" to rectify and prepare
3. Click two points on the Rectified Left image
4. See 3D distance, depth, and disparity for each point

Uses template matching along epipolar lines for precise per-point disparity.
All calibration parameters are pre-configured from final_calibration.npz.

Requirements: pip install opencv-contrib-python numpy matplotlib
Run:          python stereo_measure.py
"""

import os, sys, json, glob
import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from datetime import datetime


# ============================================================
# CONFIGURATION — edit these if you recalibrate
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Default: the October 2026 rig (session_2026-10-02_16-14-02, cam1/cam2).
# The April calibration is still here as CALIBRATION_NPZ_APRIL, for re-measuring
# April images. The two are NOT interchangeable: the rig changed between them
# (baseline 202 -> 165 mm, focal ~2100-2280 -> ~3000 px).
#
# Crossing them does not merely bias the scale, it breaks rectification, so the
# epipolar search matches the wrong pixels and the numbers are meaningless rather
# than just wrong. Measured on the 28 mm board squares of session 16-14-02:
#     October calib -> 28.04 mm  (+0.2%)
#     April  calib -> 637.91 mm  (+2178%, with depth reading 8.1 m instead of 0.8 m)
# Always match the calibration to the session. Pass --calib to switch.
CALIBRATION_NPZ = os.path.join(
    SCRIPT_DIR, '..', 'session_2026-10-02_16-14-02', 'stereo_calibration.npz')
CALIBRATION_NPZ_APRIL = os.path.join(SCRIPT_DIR, '..', 'final_calibration.npz')

# Template matching settings
TEMPLATE_PATCH_SIZE = 51      # size of patch for matching (odd number)
TEMPLATE_PATCH_LARGE = 101    # fallback larger patch for low-texture areas
TEMPLATE_SEARCH_RANGE = 1500  # max disparity search in pixels

# Reliability thresholds
CONF_GOOD = 0.70              # green: reliable match
CONF_WARN = 0.50              # yellow: marginal — use with caution
                               # below CONF_WARN: red — match rejected
MAX_REASONABLE_DISP = 1200    # physical limit: anything above is likely wrong
MIN_REASONABLE_DISP = 2       # below this, object is essentially at infinity
DEPTH_CONSISTENCY_TOL = 0.30  # 30% — flag if two points differ more than this

# SGBM settings (for visualization only)
SGBM_NUM_DISPARITIES = 176    # for the dense disparity overview
SGBM_BLOCK_SIZE = 7


# ============================================================
# CORE FUNCTIONS
# ============================================================

def load_calibration(npz_path):
    """Load calibration and compute rectification maps."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Calibration file not found: {npz_path}\n"
            f"Make sure final_calibration.npz is in the parent directory.")

    d = np.load(npz_path)

    # Two key schemas exist in this project:
    #   April  (final_calibration.npz)    -> cam0_matrix / cam0_dist / cam1_matrix / cam1_dist
    #   Oct    (stereo_calibration.npz)   -> K1 / D1 / K2 / D2
    if 'cam0_matrix' in d:
        K0, D0 = d['cam0_matrix'], d['cam0_dist']
        K1, D1 = d['cam1_matrix'], d['cam1_dist']
    elif 'K1' in d:
        K0, D0 = d['K1'], d['D1']
        K1, D1 = d['K2'], d['D2']
    else:
        raise KeyError(
            f"{os.path.basename(npz_path)} has neither cam0_matrix/cam1_matrix nor K1/K2.\n"
            f"Keys present: {sorted(d.files)}")

    R, T = d['R'], d['T']
    img_size = tuple(np.asarray(d['image_size']).astype(int))

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K0, D0, K1, D1, img_size, R, T,
        alpha=0, flags=cv2.CALIB_ZERO_DISPARITY)

    # Take the baseline from the rectified projection matrix rather than the stored
    # scalar, so focal and baseline always come from the same rectification. P2[0,3]
    # is -f*B by construction. Falls back to the stored value only if that is absent.
    if abs(float(P2[0, 0])) > 1e-9:
        baseline = abs(float(P2[0, 3]) / float(P2[0, 0]))
    else:
        baseline = float(np.asarray(d['baseline_m']).reshape(-1)[0])

    map0x, map0y = cv2.initUndistortRectifyMap(K0, D0, R1, P1, img_size, cv2.CV_32FC1)
    map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R2, P2, img_size, cv2.CV_32FC1)

    return {
        'K0': K0, 'D0': D0, 'K1': K1, 'D1': D1,
        'R': R, 'T': T, 'R1': R1, 'R2': R2,
        'P1': P1, 'P2': P2, 'Q': Q,
        'map0x': map0x, 'map0y': map0y,
        'map1x': map1x, 'map1y': map1y,
        'img_size': img_size,
        'focal': float(P1[0, 0]),
        'cx': float(P1[0, 2]),
        'cy': float(P1[1, 2]),
        'baseline': baseline,
    }


def rectify_pair(img0_path, img1_path, calib):
    """Load and rectify a stereo pair."""
    img0 = cv2.imread(img0_path)
    img1 = cv2.imread(img1_path)
    if img0 is None:
        raise FileNotFoundError(f"Cannot read: {img0_path}")
    if img1 is None:
        raise FileNotFoundError(f"Cannot read: {img1_path}")

    rect0 = cv2.remap(img0, calib['map0x'], calib['map0y'], cv2.INTER_LINEAR)
    rect1 = cv2.remap(img1, calib['map1x'], calib['map1y'], cv2.INTER_LINEAR)
    return rect0, rect1


def _match_template_1d(gray0, gray1, px, py, patch_size, search_range):
    """
    Core 1D template match along epipolar line.
    Returns: (disparity, confidence, match_x)
    """
    half = patch_size // 2
    h, w = gray0.shape
    px, py = int(round(px)), int(round(py))

    y0 = max(0, py - half)
    y1 = min(h, py + half + 1)
    x0 = max(0, px - half)
    x1 = min(w, px + half + 1)

    template = gray0[y0:y1, x0:x1]
    if template.shape[0] < 10 or template.shape[1] < 10:
        return 0, 0, 0

    search_x0 = max(0, px - search_range)
    search_x1 = min(w, px + half + 1)
    search_strip = gray1[y0:y1, search_x0:search_x1]

    if search_strip.shape[1] <= template.shape[1]:
        return 0, 0, 0

    result = cv2.matchTemplate(search_strip, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    match_x = search_x0 + max_loc[0] + half
    disparity = px - match_x
    return max(disparity, 0), max_val, match_x


def find_disparity_at_point(gray0, gray1, px, py,
                             patch_size=TEMPLATE_PATCH_SIZE,
                             search_range=TEMPLATE_SEARCH_RANGE):
    """
    Find disparity with multi-scale matching and reliability checks.

    Strategy:
      1. Try with normal patch (51px)
      2. If confidence < CONF_GOOD, retry with large patch (101px)
      3. Pick the result with higher confidence
      4. Apply sanity checks on the disparity value

    Returns: (disparity, confidence, match_x, reliability)
      reliability: 'good', 'marginal', or 'bad'
    """
    # Normal patch
    disp1, conf1, mx1 = _match_template_1d(gray0, gray1, px, py, patch_size, search_range)

    # If already great, use it
    if conf1 >= CONF_GOOD and MIN_REASONABLE_DISP <= disp1 <= MAX_REASONABLE_DISP:
        return disp1, conf1, mx1, 'good'

    # Try larger patch for more context
    disp2, conf2, mx2 = _match_template_1d(gray0, gray1, px, py, TEMPLATE_PATCH_LARGE, search_range)

    # Pick the better one
    if conf2 > conf1:
        disp, conf, mx = disp2, conf2, mx2
    else:
        disp, conf, mx = disp1, conf1, mx1

    # Sanity checks
    if disp > MAX_REASONABLE_DISP:
        return disp, conf, mx, 'bad'
    if disp < MIN_REASONABLE_DISP:
        return disp, conf, mx, 'bad'
    if conf >= CONF_GOOD:
        return disp, conf, mx, 'good'
    if conf >= CONF_WARN:
        return disp, conf, mx, 'marginal'
    return disp, conf, mx, 'bad'


def triangulate_point(px, py, disparity, calib):
    """Convert pixel + disparity to 3D point (in meters)."""
    if disparity <= 0:
        return None

    f = calib['focal']
    B = calib['baseline']
    cx = calib['cx']
    cy = calib['cy']

    Z = f * B / disparity
    X = (px - cx) * Z / f
    Y = (py - cy) * Z / f
    return np.array([X, Y, Z])


def compute_sgbm_disparity(rect0, rect1):
    """Compute dense disparity for visualization (not for measurement)."""
    bs = SGBM_BLOCK_SIZE
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=SGBM_NUM_DISPARITIES,
        blockSize=bs,
        P1=8 * 3 * bs * bs,
        P2=32 * 3 * bs * bs,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.StereoSGBM_MODE_SGBM_3WAY,
    )
    disp = stereo.compute(rect0, rect1).astype(np.float32) / 16.0
    return disp


def colorize_disparity(disp):
    """Colorize disparity map for display."""
    valid = disp > 0
    if not np.any(valid):
        return np.zeros((*disp.shape, 3), dtype=np.uint8)
    vmin, vmax = np.percentile(disp[valid], [2, 98])
    norm = np.clip((disp - vmin) / (vmax - vmin + 1e-6), 0, 1)
    norm[~valid] = 0
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


# ============================================================
# GUI APPLICATION
# ============================================================

class StereoMeasureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Stereo Distance Measurement Tool")
        self.root.geometry("1500x920")
        self.root.configure(bg='#2b2b2b')

        # State
        self.cam0_path = None
        self.cam1_path = None
        self.rect0 = self.rect1 = None
        self.gray0 = self.gray1 = None
        self.sgbm_disp = None
        self.calib = None
        self.points = []
        self.all_measurements = []

        # Zoom-confirm state: 'idle' → 'confirming' after rough click
        self.click_mode = 'idle'      # 'idle' or 'confirming'
        self.pending_rough = None     # rough click coords before zoom confirm
        self.zoom_origin = None       # (x0, y0) top-left of zoom crop in full image
        self.zoom_radius = 120        # half-size of crop in pixels (full resolution)

        # Measurement mode: 'distance' or 'circumference'
        self.measure_mode = 'distance'

        # Circumference mode state
        self.circ_center = None       # confirmed center point dict
        self.circ_edge = None         # confirmed edge point (just px,py)
        self.circ_step = 'center'     # 'center' or 'edge'
        self.all_circles = []         # list of completed circle measurements

        # Live circle preview state
        self.circ_live_preview = False
        self.circ_preview_patch = None    # matplotlib Circle artist
        self.circ_preview_radius_line = None  # line from center to cursor

        # Load calibration
        try:
            self.calib = load_calibration(CALIBRATION_NPZ)
            calib_info = (f"Loaded | focal={self.calib['focal']:.0f}px "
                          f"baseline={self.calib['baseline']*1000:.1f}mm")
        except Exception as e:
            calib_info = f"ERROR: {e}"
            messagebox.showerror("Calibration Error", str(e))

        self._build_ui(calib_info)
        self._prefill_defaults()

    def _build_ui(self, calib_info):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#2b2b2b')
        style.configure('TLabel', background='#2b2b2b', foreground='#e0e0e0')
        style.configure('TButton', font=('Segoe UI', 10))

        # --- Row 1: Title ---
        r1 = ttk.Frame(self.root); r1.pack(fill='x', padx=10, pady=(8, 2))
        ttk.Label(r1, text="Stereo Distance Measurement",
                  font=('Segoe UI', 15, 'bold'), foreground='#fff').pack(side='left')
        ttk.Label(r1, text=calib_info, foreground='#888',
                  font=('Segoe UI', 9)).pack(side='right')

        # --- Row 2: File selection ---
        r2 = ttk.Frame(self.root); r2.pack(fill='x', padx=10, pady=4)

        ttk.Label(r2, text="Left image:").pack(side='left')
        self.cam0_var = tk.StringVar(value="—")
        ttk.Label(r2, textvariable=self.cam0_var, foreground='#aaa', width=28).pack(side='left', padx=(2, 4))
        ttk.Button(r2, text="Browse", command=self._browse_cam0).pack(side='left', padx=(0, 12))

        ttk.Label(r2, text="Right image:").pack(side='left')
        self.cam1_var = tk.StringVar(value="—")
        ttk.Label(r2, textvariable=self.cam1_var, foreground='#aaa', width=28).pack(side='left', padx=(2, 4))
        ttk.Button(r2, text="Browse", command=self._browse_cam1).pack(side='left', padx=(0, 12))

        ttk.Button(r2, text="▶  Process & Rectify", command=self._process).pack(side='left', padx=6)
        ttk.Button(r2, text="Clear Points", command=self._clear).pack(side='left', padx=4)
        ttk.Button(r2, text="Save", command=self._save).pack(side='left', padx=4)
        ttk.Button(r2, text="⟳  Start Over", command=self._start_over).pack(side='left', padx=(12, 4))

        # --- Row 3: Mode toggle + Known distance ---
        r3 = ttk.Frame(self.root); r3.pack(fill='x', padx=10, pady=(0, 2))

        ttk.Label(r3, text="Mode:", font=('Segoe UI', 10, 'bold')).pack(side='left')
        self.mode_var = tk.StringVar(value='distance')
        rb_dist = ttk.Radiobutton(r3, text="Point-to-Point Distance",
                                   variable=self.mode_var, value='distance',
                                   command=self._on_mode_change)
        rb_dist.pack(side='left', padx=(4, 12))
        rb_circ = ttk.Radiobutton(r3, text="Sphere Circumference (tomatoes)",
                                   variable=self.mode_var, value='circumference',
                                   command=self._on_mode_change)
        rb_circ.pack(side='left', padx=(0, 20))

        ttk.Separator(r3, orient='vertical').pack(side='left', fill='y', padx=8)

        ttk.Label(r3, text="Known value (mm):").pack(side='left')
        self.known_var = tk.StringVar()
        e = ttk.Entry(r3, textvariable=self.known_var, width=10)
        e.pack(side='left', padx=4)
        e.bind('<Return>', lambda ev: self._update_results_panel())
        ttk.Label(r3, text="(optional — enter to see % error)", foreground='#666').pack(side='left')

        # --- Status ---
        self.status_var = tk.StringVar(value="Select images and click Process")
        ttk.Label(self.root, textvariable=self.status_var, foreground='#999',
                  font=('Segoe UI', 9)).pack(fill='x', padx=10)

        # --- Matplotlib Figure ---
        self.fig = Figure(figsize=(15, 7.5), facecolor='#2b2b2b')
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.03,
                                  wspace=0.06, hspace=0.18)

        # Layout: top row = left image (big) + right image + disparity
        #         bottom row = epipolar + results text panel
        self.ax_left = self.fig.add_subplot(2, 3, 1)
        self.ax_right = self.fig.add_subplot(2, 3, 2)
        self.ax_disp = self.fig.add_subplot(2, 3, 3)
        self.ax_epi = self.fig.add_subplot(2, 3, 4)
        self.ax_info = self.fig.add_subplot(2, 3, 5)
        self.ax_result = self.fig.add_subplot(2, 3, 6)

        for ax in self.fig.axes:
            ax.set_facecolor('#1a1a1a')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#333')

        self.ax_left.set_title('Rectified Left — click here', color='#00cc66', fontsize=10, fontweight='bold')
        self.ax_right.set_title('Rectified Right', color='#aaa', fontsize=9)
        self.ax_disp.set_title('Disparity (SGBM overview)', color='#aaa', fontsize=9)
        self.ax_epi.set_title('Epipolar alignment', color='#aaa', fontsize=9)
        self.ax_info.set_title('Match details', color='#aaa', fontsize=9)
        self.ax_result.set_title('Measurement', color='#00cc66', fontsize=10, fontweight='bold')

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=8, pady=4)
        self.canvas.mpl_connect('button_press_event', self._on_click)
        self.canvas.mpl_connect('motion_notify_event', self._on_motion)

    def _prefill_defaults(self):
        """Pre-fill with a pair from the script's own session, else an April test pair.

        Prefer a local pair: the script now lives inside the session it measures, and
        prefilling images from a different session than the loaded calibration would
        silently produce nonsense (see the CALIBRATION_NPZ note at the top).
        """
        d0 = d1 = None
        for left_cam, right_cam in (('cam1', 'cam2'), ('cam0', 'cam1')):
            left = sorted(glob.glob(os.path.join(SCRIPT_DIR, left_cam, '*.jpg')))
            right = sorted(glob.glob(os.path.join(SCRIPT_DIR, right_cam, '*.jpg')))
            if left and right:
                d0, d1 = left[0], right[0]
                break

        if d0 is None:
            d0 = os.path.join(SCRIPT_DIR, '..', 'session_2026-04-29_20-33-53',
                              'cam0', 'cam0_005_2026-04-29_20-39-27.jpg')
            d1 = os.path.join(SCRIPT_DIR, '..', 'session_2026-04-29_20-33-53',
                              'cam1', 'cam1_005_2026-04-29_20-39-27.jpg')

        if os.path.exists(d0) and os.path.exists(d1):
            self.cam0_path = os.path.abspath(d0)
            self.cam1_path = os.path.abspath(d1)
            self.cam0_var.set(os.path.basename(self.cam0_path))
            self.cam1_var.set(os.path.basename(self.cam1_path))

    def _browse_cam0(self):
        p = filedialog.askopenfilename(title="Select LEFT image (cam0 in April sessions, cam1 in October)",
                                        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if p:
            self.cam0_path = p
            self.cam0_var.set(os.path.basename(p))

    def _browse_cam1(self):
        p = filedialog.askopenfilename(title="Select RIGHT image (cam1 in April sessions, cam2 in October)",
                                        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if p:
            self.cam1_path = p
            self.cam1_var.set(os.path.basename(p))

    def _process(self):
        if not self.cam0_path or not self.cam1_path:
            messagebox.showwarning("Missing", "Select both the left and right image first.")
            return
        if not self.calib:
            messagebox.showerror("No calibration", "Calibration failed to load.")
            return

        self.status_var.set("Processing... (rectifying images)")
        self.root.update()

        try:
            self.rect0, self.rect1 = rectify_pair(self.cam0_path, self.cam1_path, self.calib)
            self.gray0 = cv2.cvtColor(self.rect0, cv2.COLOR_BGR2GRAY)
            self.gray1 = cv2.cvtColor(self.rect1, cv2.COLOR_BGR2GRAY)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.status_var.set(f"Error: {e}")
            return

        self.points = []
        self.status_var.set("Computing overview disparity...")
        self.root.update()

        # SGBM for visualization only
        try:
            self.sgbm_disp = compute_sgbm_disparity(self.rect0, self.rect1)
        except:
            self.sgbm_disp = np.zeros(self.gray0.shape, dtype=np.float32)

        self._draw_all()
        self.status_var.set("Ready — click two points on the Rectified Left image to measure 3D distance")

    def _draw_all(self):
        """Redraw all panels."""
        r0 = cv2.cvtColor(self.rect0, cv2.COLOR_BGR2RGB)
        r1 = cv2.cvtColor(self.rect1, cv2.COLOR_BGR2RGB)
        dc = cv2.cvtColor(colorize_disparity(self.sgbm_disp), cv2.COLOR_BGR2RGB)

        # Epipolar
        epi = np.hstack([r0, r1])
        step = max(epi.shape[0] // 20, 30)
        for y in range(0, epi.shape[0], step):
            cv2.line(epi, (0, y), (epi.shape[1], y), (0, 255, 0), 2)

        for ax in self.fig.axes:
            ax.clear()
            ax.set_facecolor('#1a1a1a')
            ax.set_xticks([]); ax.set_yticks([])

        self.ax_left.imshow(r0)
        self.ax_left.set_title('Rectified Left — click here', color='#00cc66', fontsize=10, fontweight='bold')
        self.ax_right.imshow(r1)
        self.ax_right.set_title('Rectified Right', color='#aaa', fontsize=9)
        self.ax_disp.imshow(dc)
        self.ax_disp.set_title('Disparity (SGBM overview)', color='#aaa', fontsize=9)
        self.ax_epi.imshow(epi)
        self.ax_epi.set_title('Epipolar alignment', color='#aaa', fontsize=9)

        if self.measure_mode == 'circumference':
            self._draw_circles()
            self._update_circ_results_panel()
        else:
            self._draw_points()
            self._update_results_panel()
        self.canvas.draw()

    def _on_mode_change(self):
        """Handle mode toggle between distance and circumference."""
        self.measure_mode = self.mode_var.get()
        self._clear()
        if self.measure_mode == 'distance':
            self.status_var.set("DISTANCE mode — click two points to measure 3D distance")
        else:
            self.status_var.set("CIRCUMFERENCE mode — click center of tomato, then its edge")

    def _on_click(self, event):
        if self.gray0 is None or event.xdata is None:
            return

        # ── ZOOM CONFIRM: user clicked on the ZOOM panel ──
        if self.click_mode == 'confirming' and event.inaxes == self.ax_info:
            zx, zy = float(event.xdata), float(event.ydata)
            zox, zoy = self.zoom_origin
            px = zox + zx
            py = zoy + zy
            self.click_mode = 'idle'
            self.pending_rough = None

            if self.measure_mode == 'distance':
                self._register_point(px, py)
            else:
                self._register_circ_point(px, py)
            return

        # ── CIRCUMFERENCE: live preview edge confirm from ZOOM panel ──
        if self.circ_live_preview and event.inaxes == self.ax_info:
            # Convert zoom coords to full image coords
            zox, zoy = self.zoom_origin
            edge_px = zox + float(event.xdata)
            edge_py = zoy + float(event.ydata)
            self._register_circ_point(edge_px, edge_py)
            return

        # ── ROUGH CLICK on LEFT image → show zoom ──
        if event.inaxes == self.ax_left:
            rough_px, rough_py = float(event.xdata), float(event.ydata)

            if self.measure_mode == 'distance':
                if len(self.points) >= 2:
                    self.points = []

            self.pending_rough = (rough_px, rough_py)
            self.click_mode = 'confirming'

            if self.measure_mode == 'circumference':
                self._show_zoom_panel(rough_px, rough_py, extra_label="CENTER")
            else:
                self._show_zoom_panel(rough_px, rough_py)
            return

    def _on_motion(self, event):
        """Handle mouse motion for live circle preview on the ZOOM panel."""
        if not self.circ_live_preview or event.inaxes != self.ax_info:
            return
        if event.xdata is None or self.circ_center is None or self.zoom_origin is None:
            return

        # Mouse position in zoom-panel local coords
        local_mx, local_my = float(event.xdata), float(event.ydata)

        # Center position in zoom-panel local coords
        zox, zoy = self.zoom_origin
        local_cx = self.circ_center['px'] - zox
        local_cy = self.circ_center['py'] - zoy

        # Pixel radius (same in local and full-image coords)
        dx = local_mx - local_cx
        dy = local_my - local_cy
        pixel_r = np.sqrt(dx * dx + dy * dy)

        # Real-world size
        depth = self.circ_center['depth']
        focal = self.calib['focal']
        if depth > 0 and pixel_r > 3:
            real_r_m = pixel_r * depth / focal
            diam_mm = real_r_m * 2 * 1000
            circ_mm = np.pi * diam_mm
            size_text = (f"Dia: {diam_mm:.1f}mm ({diam_mm/10:.2f}cm) | "
                         f"Circ: {circ_mm:.1f}mm ({circ_mm/10:.2f}cm)")
        else:
            size_text = "Move to edge..."

        # Update preview circle on zoom panel
        if self.circ_preview_patch is not None:
            self.circ_preview_patch.set_radius(pixel_r)
            self.circ_preview_patch.set_visible(True)
        else:
            import matplotlib.patches as mpatches
            self.circ_preview_patch = mpatches.Circle(
                (local_cx, local_cy), pixel_r, fill=False,
                edgecolor='#00ff88', linewidth=2, linestyle='--', alpha=0.85)
            self.ax_info.add_patch(self.circ_preview_patch)

        # Update radius line on zoom panel
        if self.circ_preview_radius_line is not None:
            self.circ_preview_radius_line.set_data([local_cx, local_mx], [local_cy, local_my])
            self.circ_preview_radius_line.set_visible(True)
        else:
            self.circ_preview_radius_line, = self.ax_info.plot(
                [local_cx, local_mx], [local_cy, local_my],
                '-', color='#00ff88', lw=1.5, alpha=0.6)

        self.status_var.set(f"r={pixel_r:.0f}px | {size_text} | CLICK on zoom to confirm edge")
        self.canvas.draw_idle()

    def _show_zoom_panel(self, cx, cy, extra_label=None):
        """Show a zoomed crop on ax_info so the user can click precisely."""
        r = self.zoom_radius
        h, w = self.gray0.shape
        x0 = int(max(0, round(cx) - r))
        y0 = int(max(0, round(cy) - r))
        x1 = int(min(w, round(cx) + r))
        y1 = int(min(h, round(cy) + r))
        self.zoom_origin = (x0, y0)

        crop = cv2.cvtColor(self.rect0[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

        self.ax_info.clear()
        self.ax_info.set_facecolor('#1a1a1a')
        self.ax_info.imshow(crop, aspect='equal')

        # Draw crosshair at rough position
        local_cx = round(cx) - x0
        local_cy = round(cy) - y0
        self.ax_info.axvline(local_cx, color='#ffaa00', lw=0.8, alpha=0.5, ls=':')
        self.ax_info.axhline(local_cy, color='#ffaa00', lw=0.8, alpha=0.5, ls=':')

        # Green border to signal "click here"
        for sp in self.ax_info.spines.values():
            sp.set_color('#00cc66')
            sp.set_linewidth(2)

        if extra_label:
            zoom_title = f'ZOOM — click to place {extra_label}'
        else:
            pnum = len(self.points) + 1
            zoom_title = f'ZOOM — click here to place P{pnum} precisely'
        self.ax_info.set_title(zoom_title, color='#00cc66', fontsize=10, fontweight='bold')
        self.ax_info.set_xticks([]); self.ax_info.set_yticks([])

        # Also mark the rough click on the overview
        self.ax_left.plot(cx, cy, '+', color='#ffaa00', markersize=18, markeredgewidth=1.5, alpha=0.6)

        self.status_var.set(
            f"Rough position: ({cx:.0f}, {cy:.0f}) — now click the ZOOMED panel (bottom center)")
        self.canvas.draw()

    def _register_point(self, px, py):
        """Register a confirmed point, run template matching, update display."""
        disp, conf, match_x, reliability = find_disparity_at_point(
            self.gray0, self.gray1, px, py)

        pt3d = triangulate_point(px, py, disp, self.calib) if reliability != 'bad' else None

        self.points.append({
            'px': px, 'py': py,
            'disp': disp, 'conf': conf,
            'match_x': match_x,
            'point3d': pt3d,
            'depth': pt3d[2] if pt3d is not None else -1,
            'reliability': reliability,
        })

        pnum = len(self.points)
        if reliability == 'bad':
            self.status_var.set(
                f"⚠ P{pnum}: UNRELIABLE (conf={conf:.3f}) — "
                f"try clicking on a more textured area (edges, corners, patterns)")
        elif reliability == 'marginal':
            self.status_var.set(
                f"⚠ P{pnum}: MARGINAL (conf={conf:.3f}, disp={disp:.0f}) — "
                f"result may be inaccurate. "
                + ("Click left image for P2" if pnum == 1 else ""))
        else:
            self.status_var.set(
                f"✓ P{pnum}: ({px:.0f},{py:.0f}) disp={disp:.1f}px "
                f"depth={pt3d[2]:.3f}m conf={conf:.3f}"
                + (" — click left image for second point" if pnum == 1 else ""))

        if pnum == 2:
            p1, p2 = self.points[0], self.points[1]
            if p1['point3d'] is not None and p2['point3d'] is not None:
                dist = np.linalg.norm(p2['point3d'] - p1['point3d'])
                warnings = []

                # Check depth consistency
                if p1['depth'] > 0 and p2['depth'] > 0:
                    avg_d = (p1['depth'] + p2['depth']) / 2
                    diff_ratio = abs(p1['depth'] - p2['depth']) / avg_d
                    if diff_ratio > DEPTH_CONSISTENCY_TOL:
                        warnings.append(
                            f"depths differ by {diff_ratio*100:.0f}% "
                            f"({p1['depth']:.2f}m vs {p2['depth']:.2f}m)")

                # Check reliability
                if p1['reliability'] == 'bad' or p2['reliability'] == 'bad':
                    warnings.append("one or both points have unreliable matches")
                elif p1['reliability'] == 'marginal' or p2['reliability'] == 'marginal':
                    warnings.append("one or both points have marginal confidence")

                self.all_measurements.append({
                    'p1': p1.copy(), 'p2': p2.copy(),
                    'distance_m': dist, 'distance_mm': dist * 1000,
                    'warnings': warnings,
                    'timestamp': datetime.now().isoformat(),
                })

                if warnings:
                    self.status_var.set(
                        f"Distance: {dist*1000:.1f} mm — ⚠ WARNING: {'; '.join(warnings)}")
                else:
                    self.status_var.set(
                        f"✓ Distance: {dist*1000:.1f} mm — click left image for new measurement")
            else:
                self.status_var.set(
                    "Cannot compute distance — one or both points have no valid match. "
                    "Try more textured areas.")

        self._draw_all()

    # ── CIRCUMFERENCE MODE ──────────────────────────────────

    def _stop_live_preview(self):
        """Clean up live preview artists."""
        self.circ_live_preview = False
        if self.circ_preview_patch is not None:
            self.circ_preview_patch.set_visible(False)
            self.circ_preview_patch = None
        if self.circ_preview_radius_line is not None:
            self.circ_preview_radius_line.set_visible(False)
            self.circ_preview_radius_line = None

    def _show_circ_zoom(self, cx, cy):
        """Show a zoomed crop around center for the circumference live preview."""
        r = 250  # larger crop for tomato sizing (250px radius = 500px square)
        h, w = self.gray0.shape
        x0 = int(max(0, round(cx) - r))
        y0 = int(max(0, round(cy) - r))
        x1 = int(min(w, round(cx) + r))
        y1 = int(min(h, round(cy) + r))
        self.zoom_origin = (x0, y0)

        crop = cv2.cvtColor(self.rect0[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

        self.ax_info.clear()
        self.ax_info.set_facecolor('#1a1a1a')
        self.ax_info.imshow(crop, aspect='equal')

        # Draw center crosshair on zoom
        local_cx = round(cx) - x0
        local_cy = round(cy) - y0
        self.ax_info.plot(local_cx, local_cy, '+', color='#ffaa00',
                          markersize=16, markeredgewidth=2)

        # Green border
        for sp in self.ax_info.spines.values():
            sp.set_color('#00cc66')
            sp.set_linewidth(2)

        self.ax_info.set_title(
            'ZOOM — move mouse to edge, click to confirm',
            color='#00cc66', fontsize=10, fontweight='bold')
        self.ax_info.set_xticks([]); self.ax_info.set_yticks([])
        self.canvas.draw()

    def _register_circ_point(self, px, py):
        """Handle a confirmed click in circumference mode."""
        if self.circ_step == 'center':
            # Register center: get depth via template matching
            disp, conf, match_x, reliability = find_disparity_at_point(
                self.gray0, self.gray1, px, py)
            pt3d = triangulate_point(px, py, disp, self.calib) if reliability != 'bad' else None

            self.circ_center = {
                'px': px, 'py': py, 'disp': disp, 'conf': conf,
                'match_x': match_x, 'point3d': pt3d,
                'depth': pt3d[2] if pt3d is not None else -1,
                'reliability': reliability,
            }
            self.circ_edge = None
            self.circ_step = 'edge'

            # Activate live preview
            self._stop_live_preview()  # clean any stale preview

            if reliability == 'bad':
                self.circ_live_preview = False
                self.status_var.set(
                    f"Center: UNRELIABLE match (conf={conf:.3f}) — "
                    f"try the center of the tomato where there's texture. "
                    f"Click a new center.")
                self.circ_step = 'center'  # reset so they can retry
                self._draw_all()
            else:
                # Show zoomed crop around center for live preview
                self.circ_live_preview = True
                self._draw_all()
                self._show_circ_zoom(px, py)
                self.status_var.set(
                    f"Center: ({px:.0f},{py:.0f}), depth={self.circ_center['depth']:.3f}m — "
                    f"MOVE mouse on ZOOM panel to size the circle, then CLICK to confirm")

        elif self.circ_step == 'edge':
            # Stop live preview
            self._stop_live_preview()

            # Register edge point (no depth needed, just pixel position)
            self.circ_edge = {'px': px, 'py': py}

            # Compute pixel radius
            dx = px - self.circ_center['px']
            dy = py - self.circ_center['py']
            pixel_radius = np.sqrt(dx * dx + dy * dy)

            # Convert to real-world size using depth at center
            depth = self.circ_center['depth']
            reliability = self.circ_center['reliability']

            if depth > 0 and reliability != 'bad':
                focal = self.calib['focal']
                real_radius_m = pixel_radius * depth / focal
                real_diameter_mm = real_radius_m * 2 * 1000
                circumference_mm = np.pi * real_diameter_mm

                circle_data = {
                    'center': self.circ_center.copy(),
                    'edge': self.circ_edge.copy(),
                    'pixel_radius': pixel_radius,
                    'depth_m': depth,
                    'diameter_mm': real_diameter_mm,
                    'diameter_cm': real_diameter_mm / 10,
                    'circumference_mm': circumference_mm,
                    'circumference_cm': circumference_mm / 10,
                    'reliability': reliability,
                    'timestamp': datetime.now().isoformat(),
                }
                self.all_circles.append(circle_data)

                self.status_var.set(
                    f"Tomato #{len(self.all_circles)}: "
                    f"diameter={real_diameter_mm:.1f}mm ({real_diameter_mm/10:.2f}cm), "
                    f"circumference={circumference_mm:.1f}mm ({circumference_mm/10:.2f}cm) — "
                    f"click next tomato center or Clear")
            else:
                self.status_var.set(
                    "Cannot compute — center depth was unreliable. Try again on a textured spot.")

            # Reset for next tomato
            self.circ_step = 'center'
            self._draw_all()

    def _draw_circles(self):
        """Draw all circle overlays and the in-progress circle."""
        import matplotlib.patches as mpatches

        # Draw completed circles
        for i, c in enumerate(self.all_circles):
            cx, cy = c['center']['px'], c['center']['py']
            pr = c['pixel_radius']
            rel = c['reliability']
            color = '#00cc66' if rel == 'good' else '#ffaa00' if rel == 'marginal' else '#ff4444'

            circle = mpatches.Circle((cx, cy), pr, fill=False, edgecolor=color,
                                      linewidth=2, linestyle='-', alpha=0.85)
            self.ax_left.add_patch(circle)

            # Center dot
            self.ax_left.plot(cx, cy, '+', color=color, markersize=12, markeredgewidth=1.5)

            # Label
            self.ax_left.annotate(
                f"T{i+1}: {c['diameter_mm']:.1f}mm",
                (cx, cy - pr - 8), ha='center', va='bottom',
                color=color, fontsize=8, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', fc='#000000cc', ec=color, lw=0.5))

        # Draw in-progress: center placed, waiting for edge
        if self.circ_center and self.circ_edge is None and self.circ_step == 'edge':
            cx, cy = self.circ_center['px'], self.circ_center['py']
            self.ax_left.plot(cx, cy, '+', color='#ffaa00', markersize=16, markeredgewidth=2)
            self.ax_left.annotate(
                "center (click edge next)", (cx, cy),
                xytext=(12, 12), textcoords='offset points',
                color='#ffaa00', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.2', fc='#000000cc', ec='#ffaa00', lw=0.5))

    def _update_circ_results_panel(self):
        """Draw circumference measurement results."""
        ax = self.ax_result
        ax.clear()
        ax.set_facecolor('#1a1a1a')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(0, 10); ax.set_ylim(0, 10)
        ax.set_title('Circumference', color='#00cc66', fontsize=10, fontweight='bold')

        y = 9.5
        ax.text(0.3, y, "SPHERE CIRCUMFERENCE MODE", color='#00cc66', fontsize=8, fontweight='bold')
        y -= 0.5
        ax.text(0.3, y, "Click center, then edge of each tomato", color='#666', fontsize=7.5)
        y -= 0.9

        if not self.all_circles:
            if self.circ_center and self.circ_step == 'edge':
                rel = self.circ_center.get('reliability', 'good')
                c = '#00ff88' if rel == 'good' else '#ffaa00' if rel == 'marginal' else '#ff2222'
                ax.text(0.3, y, f"Center: ({self.circ_center['px']:.0f}, {self.circ_center['py']:.0f})",
                        color=c, fontsize=9, fontweight='bold')
                y -= 0.5
                ax.text(0.5, y, f"Depth: {self.circ_center['depth']:.4f} m  |  Conf: {self.circ_center['conf']:.3f}",
                        color='#aaa', fontsize=8)
                y -= 0.6
                ax.text(0.3, y, "Now click the edge...", color='#ffaa00', fontsize=9)
            else:
                ax.text(0.3, y, "Click the center of a tomato to begin", color='#888', fontsize=9)
            return

        for i, c in enumerate(self.all_circles):
            rel = c['reliability']
            tc = '#00ff88' if rel == 'good' else '#ffaa00' if rel == 'marginal' else '#ff4444'

            ax.text(0.3, y, f"Tomato #{i+1}", color=tc, fontsize=10, fontweight='bold')
            y -= 0.55
            ax.text(0.5, y, f"Depth: {c['depth_m']:.3f} m  |  Pixel radius: {c['pixel_radius']:.0f} px",
                    color='#aaa', fontsize=7.5)
            y -= 0.5
            ax.text(0.5, y, f"Diameter:  {c['diameter_mm']:.1f} mm  ({c['diameter_cm']:.2f} cm)",
                    color='#ddd', fontsize=9)
            y -= 0.5
            ax.text(0.5, y, f"Circumference:  {c['circumference_mm']:.1f} mm  ({c['circumference_cm']:.2f} cm)",
                    color=tc, fontsize=9, fontweight='bold')
            y -= 0.6

            # Known value comparison
            try:
                known = float(self.known_var.get())
                if known > 0:
                    err = abs(c['circumference_mm'] - known)
                    pct = err / known * 100
                    ec = '#00ff88' if pct < 5 else '#ffaa00' if pct < 15 else '#ff4444'
                    ax.text(0.5, y, f"vs known {known:.1f}mm: error {err:.1f}mm ({pct:.1f}%)",
                            color=ec, fontsize=8)
                    y -= 0.5
            except (ValueError, TypeError):
                pass

            y -= 0.3

        # In-progress center
        if self.circ_center and self.circ_step == 'edge' and self.circ_edge is None:
            ax.text(0.3, y, f"Next: edge click pending...", color='#ffaa00', fontsize=8)

    def _draw_points(self):
        """Draw point markers, match visualization, color-coded by reliability."""
        base_colors = ['#00ff88', '#ff4488']
        reliability_colors = {'good': None, 'marginal': '#ffaa00', 'bad': '#ff2222'}
        r1_rgb = cv2.cvtColor(self.rect1, cv2.COLOR_BGR2RGB) if self.rect1 is not None else None

        for i, p in enumerate(self.points):
            rel = p.get('reliability', 'good')
            c = reliability_colors.get(rel) or base_colors[i]

            # Reliability badge
            rel_tag = ""
            if rel == 'bad':
                rel_tag = " ✗"
            elif rel == 'marginal':
                rel_tag = " ?"

            # Mark on left image
            self.ax_left.plot(p['px'], p['py'], 'o', color=c, markersize=10,
                              markeredgewidth=2, markerfacecolor='none')
            self.ax_left.plot(p['px'], p['py'], '.', color=c, markersize=4)

            # Bad reliability: draw X through the marker
            if rel == 'bad':
                sz = 14
                self.ax_left.plot([p['px']-sz, p['px']+sz], [p['py']-sz, p['py']+sz],
                                  '-', color='#ff2222', lw=2, alpha=0.8)
                self.ax_left.plot([p['px']-sz, p['px']+sz], [p['py']+sz, p['py']-sz],
                                  '-', color='#ff2222', lw=2, alpha=0.8)

            label = f"P{i+1} d={p['disp']:.0f} c={p['conf']:.2f}{rel_tag}"
            self.ax_left.annotate(
                label, (p['px'], p['py']),
                xytext=(12, -14), textcoords='offset points',
                color=c, fontsize=7, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', fc='#000000cc', ec=c, lw=0.5))
            self.ax_left.axhline(p['py'], color=c, alpha=0.15, lw=0.8, ls='--')

            # Mark match on right image
            if p['match_x'] > 0 and rel != 'bad':
                self.ax_right.plot(p['match_x'], p['py'], 'o', color=c, markersize=10,
                                   markeredgewidth=2, markerfacecolor='none')
                self.ax_right.axhline(p['py'], color=c, alpha=0.15, lw=0.8, ls='--')

        # Line between points on left image
        if len(self.points) == 2:
            any_bad = any(p.get('reliability') == 'bad' for p in self.points)
            line_color = '#ff4444' if any_bad else 'white'
            line_style = ':' if any_bad else '--'
            self.ax_left.plot(
                [self.points[0]['px'], self.points[1]['px']],
                [self.points[0]['py'], self.points[1]['py']],
                line_style, color=line_color, lw=1.5, alpha=0.6)

        # Info panel: show match strip (only when not in zoom-confirm mode)
        if self.click_mode != 'confirming':
            self.ax_info.set_title('Match details', color='#aaa', fontsize=9)
            for sp in self.ax_info.spines.values():
                sp.set_color('#333')
                sp.set_linewidth(0.5)
            if self.points and r1_rgb is not None:
                p = self.points[-1]
                py_int = int(round(p['py']))
                h = self.gray0.shape[0]
                strip_h = 60
                y0 = max(0, py_int - strip_h // 2)
                y1 = min(h, py_int + strip_h // 2)
                strip_left = cv2.cvtColor(self.rect0, cv2.COLOR_BGR2RGB)[y0:y1, :]
                strip_right = r1_rgb[y0:y1, :]
                combined = np.vstack([strip_left, strip_right])
                self.ax_info.imshow(combined)
                px_int = int(round(p['px']))
                mx = int(round(p['match_x']))
                self.ax_info.axvline(px_int, color='#00ff88', lw=1, alpha=0.7)
                self.ax_info.axvline(mx, color='#ff4488', lw=1, alpha=0.7, ls='--')
                self.ax_info.set_title(
                    f"Match strip (row {py_int}) | disp={p['disp']:.0f}px conf={p['conf']:.3f}",
                    color='#aaa', fontsize=8)

    def _update_results_panel(self):
        """Draw measurement results text."""
        ax = self.ax_result
        ax.clear()
        ax.set_facecolor('#1a1a1a')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(0, 10); ax.set_ylim(0, 10)
        ax.set_title('Measurement', color='#00cc66', fontsize=10, fontweight='bold')

        y = 9.5
        ax.text(0.3, y, f"Focal: {self.calib['focal']:.0f}px | "
                         f"Baseline: {self.calib['baseline']*1000:.1f}mm",
                color='#666', fontsize=7.5)
        y -= 0.8

        for i, p in enumerate(self.points):
            rel = p.get('reliability', 'good')
            conf_color = '#00ff88' if rel == 'good' else '#ffaa00' if rel == 'marginal' else '#ff2222'
            label_color = conf_color

            rel_label = {'good': '', 'marginal': ' (MARGINAL)', 'bad': ' (UNRELIABLE)'}
            ax.text(0.3, y, f"P{i+1}: ({p['px']:.0f}, {p['py']:.0f}){rel_label.get(rel, '')}",
                    color=label_color, fontsize=9, fontweight='bold')
            y -= 0.55
            ax.text(0.5, y, f"Disparity: {p['disp']:.1f} px", color='#aaa', fontsize=8)
            y -= 0.4
            ax.text(0.5, y, f"Confidence: {p['conf']:.3f}",
                    color=conf_color, fontsize=8, fontweight='bold')
            y -= 0.5
            if p['point3d'] is not None:
                ax.text(0.5, y, f"Depth: {p['depth']:.4f} m", color='#aaa', fontsize=8)
                y -= 0.4
                pt = p['point3d']
                ax.text(0.5, y, f"3D: ({pt[0]*1000:.1f}, {pt[1]*1000:.1f}, {pt[2]*1000:.1f}) mm",
                        color='#777', fontsize=7)
            elif rel == 'bad':
                ax.text(0.5, y, "Match rejected — click textured area", color='#ff4444', fontsize=7)
            y -= 0.7

        if len(self.points) == 2:
            p1, p2 = self.points
            any_bad = p1.get('reliability') == 'bad' or p2.get('reliability') == 'bad'

            if any_bad:
                ax.text(0.3, y, "DISTANCE UNAVAILABLE", color='#ff4444', fontsize=11, fontweight='bold')
                y -= 0.6
                ax.text(0.3, y, "One or both points have unreliable\nmatches. Try more textured areas\n"
                        "(edges, corners, patterns — not\nuniform surfaces).",
                        color='#aa6666', fontsize=7.5)
            elif p1['point3d'] is not None and p2['point3d'] is not None:
                d3d = np.linalg.norm(p2['point3d'] - p1['point3d'])
                d_mm = d3d * 1000

                # Depth consistency warning
                any_marginal = p1.get('reliability') == 'marginal' or p2.get('reliability') == 'marginal'
                depth_warn = False
                if p1['depth'] > 0 and p2['depth'] > 0:
                    avg_d = (p1['depth'] + p2['depth']) / 2
                    if abs(p1['depth'] - p2['depth']) / avg_d > DEPTH_CONSISTENCY_TOL:
                        depth_warn = True

                dist_color = '#ffaa00' if (any_marginal or depth_warn) else '#00cc66'

                ax.text(0.3, y, f"DISTANCE", color='#888', fontsize=8)
                y -= 0.65
                ax.text(0.3, y, f"{d_mm:.1f} mm", color=dist_color, fontsize=16, fontweight='bold')
                y -= 0.45
                ax.text(0.3, y, f"({d3d:.5f} m)", color='#888', fontsize=8)
                y -= 0.55

                dx = (p2['point3d'][0] - p1['point3d'][0]) * 1000
                dy = (p2['point3d'][1] - p1['point3d'][1]) * 1000
                dz = (p2['point3d'][2] - p1['point3d'][2]) * 1000
                ax.text(0.3, y, f"ΔX={dx:.1f}  ΔY={dy:.1f}  ΔZ={dz:.1f} mm", color='#666', fontsize=7.5)
                y -= 0.6

                if depth_warn:
                    ax.text(0.3, y, f"⚠ Depths differ: {p1['depth']:.2f}m vs {p2['depth']:.2f}m",
                            color='#ffaa00', fontsize=7.5, fontweight='bold')
                    y -= 0.45

                if any_marginal:
                    ax.text(0.3, y, "⚠ Marginal confidence — treat with caution",
                            color='#ffaa00', fontsize=7.5)
                    y -= 0.45

                try:
                    known = float(self.known_var.get())
                    if known > 0:
                        err = abs(d_mm - known)
                        pct = err / known * 100
                        ec = '#00ff88' if pct < 5 else '#ffaa00' if pct < 15 else '#ff4444'
                        ax.text(0.3, y, f"Known: {known:.1f} mm", color='#aaa', fontsize=9)
                        y -= 0.55
                        ax.text(0.3, y, f"Error: {err:.1f} mm ({pct:.1f}%)",
                                color=ec, fontsize=11, fontweight='bold')
                except (ValueError, TypeError):
                    pass

    def _start_over(self):
        """Full reset — clear images, points, measurements, all panels."""
        self._stop_live_preview()
        self.cam0_path = None
        self.cam1_path = None
        self.rect0 = self.rect1 = None
        self.gray0 = self.gray1 = None
        self.sgbm_disp = None
        self.points = []
        self.all_measurements = []
        self.click_mode = 'idle'
        self.pending_rough = None
        self.circ_center = None
        self.circ_edge = None
        self.circ_step = 'center'
        self.all_circles = []
        self.measure_mode = 'distance'
        self.mode_var.set('distance')

        self.cam0_var.set("—")
        self.cam1_var.set("—")
        self.known_var.set("")

        # Clear all axes
        for ax in self.fig.axes:
            ax.clear()
            ax.set_facecolor('#1a1a1a')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#333')
                sp.set_linewidth(0.5)

        self.ax_left.set_title('Rectified Left — click here', color='#00cc66', fontsize=10, fontweight='bold')
        self.ax_right.set_title('Rectified Right', color='#aaa', fontsize=9)
        self.ax_disp.set_title('Disparity (SGBM overview)', color='#aaa', fontsize=9)
        self.ax_epi.set_title('Epipolar alignment', color='#aaa', fontsize=9)
        self.ax_info.set_title('Match details', color='#aaa', fontsize=9)
        self.ax_result.set_title('Measurement', color='#00cc66', fontsize=10, fontweight='bold')

        self.canvas.draw()
        self.status_var.set("Reset — select new images and click Process")

    def _clear(self):
        self.points = []
        self.click_mode = 'idle'
        self.pending_rough = None
        self._stop_live_preview()
        self.circ_center = None
        self.circ_edge = None
        self.circ_step = 'center'
        self.all_circles = []
        if self.rect0 is not None:
            self._draw_all()
        if self.measure_mode == 'circumference':
            self.status_var.set("Cleared — click center of a tomato")
        else:
            self.status_var.set("Points cleared — click left image to measure")

    def _save(self):
        if self.rect0 is None:
            messagebox.showinfo("Nothing to save", "Process images first.")
            return

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        prefix = os.path.join(SCRIPT_DIR, f"measure_{ts}")

        cv2.imwrite(f"{prefix}_rect0.jpg", self.rect0)
        cv2.imwrite(f"{prefix}_rect1.jpg", self.rect1)
        cv2.imwrite(f"{prefix}_disp.jpg", colorize_disparity(self.sgbm_disp))
        self.fig.savefig(f"{prefix}_figure.png", dpi=150, facecolor='#2b2b2b', bbox_inches='tight')

        data = {
            'timestamp': ts,
            'mode': self.measure_mode,
            'cam0': self.cam0_path, 'cam1': self.cam1_path,
            'calibration': CALIBRATION_NPZ,
            'focal_px': self.calib['focal'],
            'baseline_mm': self.calib['baseline'] * 1000,
            'distance_measurements': [{
                'p1_px': [m['p1']['px'], m['p1']['py']],
                'p2_px': [m['p2']['px'], m['p2']['py']],
                'p1_disp': m['p1']['disp'], 'p2_disp': m['p2']['disp'],
                'p1_depth_m': float(m['p1']['depth']), 'p2_depth_m': float(m['p2']['depth']),
                'distance_mm': m['distance_mm'],
            } for m in self.all_measurements],
            'circumference_measurements': [{
                'center_px': [c['center']['px'], c['center']['py']],
                'edge_px': [c['edge']['px'], c['edge']['py']],
                'depth_m': c['depth_m'],
                'pixel_radius': c['pixel_radius'],
                'diameter_mm': c['diameter_mm'],
                'diameter_cm': c['diameter_cm'],
                'circumference_mm': c['circumference_mm'],
                'circumference_cm': c['circumference_cm'],
                'reliability': c['reliability'],
            } for c in self.all_circles],
        }
        with open(f"{prefix}_data.json", 'w') as f:
            json.dump(data, f, indent=2)

        self.status_var.set(f"Saved: {prefix}_*")
        messagebox.showinfo("Saved", f"Files saved with prefix:\n{os.path.basename(prefix)}")


def main():
    global CALIBRATION_NPZ

    import argparse
    ap = argparse.ArgumentParser(description="Stereo distance / circumference measurement tool.")
    ap.add_argument('--calib', default=None,
                    help="Calibration .npz to use. Default: the October 2026 rig.")
    ap.add_argument('--april', action='store_true',
                    help="Shortcut for the April 2026 calibration (202 mm baseline).")
    args = ap.parse_args()

    if args.calib:
        CALIBRATION_NPZ = args.calib
    elif args.april:
        CALIBRATION_NPZ = CALIBRATION_NPZ_APRIL

    print(f"Calibration: {os.path.abspath(CALIBRATION_NPZ)}")

    root = tk.Tk()
    app = StereoMeasureApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()

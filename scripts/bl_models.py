"""Model wrappers for stages D and E. Weights and versions: models/MODELS.md.

Stereo: disparity(L, R) -> (disp, s): disparity in FULL-resolution pixels on a grid downscaled by s
(so pixel (u, v) of the full image is at (u*s, v*s) of the grid).
Monocular: depth(L, f_px) -> metric depth (m) at full resolution.
"""
import argparse
import os
import sys
import types

import cv2
import numpy as np
import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
M = os.path.join(ROOT, "models")
DEV = "cuda"


def _pad32(x):
    h, w = x.shape[:2]
    return np.pad(x, ((0, (32 - h % 32) % 32), (0, (32 - w % 32) % 32), (0, 0)), mode="edge")


def _tensor(img):
    return torch.from_numpy(_pad32(img[..., ::-1].copy())).permute(2, 0, 1)[None].float().to(DEV)


class SGBM:
    def __init__(self, s=0.25):
        self.s = s
        self.name = f"SGBM ({'full' if s == 1 else f'1/{round(1/s)}'})"
        nd = int(np.ceil(512 * s / 16) * 16)          # covers Z >= ~0.7 m at every scale
        bs = 5
        self.m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * 3 * bs * bs,
                                       P2=32 * 3 * bs * bs, disp12MaxDiff=1, uniquenessRatio=10,
                                       speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def disparity(self, L, R):
        a, b = [cv2.resize(x, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA) if self.s != 1 else x
                for x in (L, R)]
        # SGBM leaves the leftmost numDisparities columns empty: pad on the left, then crop
        nd = self.m.getNumDisparities()
        a, b = [cv2.copyMakeBorder(x, 0, 0, nd, 0, cv2.BORDER_REPLICATE) for x in (a, b)]
        d = self.m.compute(a, b).astype(np.float32)[:, nd:] / 16.0
        d[d <= 0] = np.nan
        return d / self.s, self.s


class RAFT:
    def __init__(self, s=0.25, weights="raftstereo-middlebury.pth"):
        sys.path.insert(0, os.path.join(M, "raft_stereo"))
        sys.path.insert(0, os.path.join(M, "raft_stereo", "core"))
        from raft_stereo import RAFTStereo
        args = argparse.Namespace(hidden_dims=[128] * 3, corr_implementation="reg", shared_backbone=False,
                                  corr_levels=4, corr_radius=4, n_downsample=2, context_norm="batch",
                                  slow_fast_gru=False, n_gru_layers=3, mixed_precision=True)
        net = RAFTStereo(args)
        sd = torch.load(os.path.join(M, "raft_stereo", "weights", weights), map_location="cpu", weights_only=True)
        net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
        self.net, self.s = net.to(DEV).eval(), s
        self.name = f"RAFT-Stereo (1/{round(1/s)})"

    @torch.no_grad()
    def disparity(self, L, R):
        a, b = [cv2.resize(x, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA) for x in (L, R)]
        _, flow = self.net(_tensor(a), _tensor(b), iters=32, test_mode=True)
        return -flow[0, 0].float().cpu().numpy()[: a.shape[0], : a.shape[1]] / self.s, self.s


class FoundationStereo:
    def __init__(self, s=0.25, model="23-51-11"):
        for k in [k for k in sys.modules if k == "core" or k.startswith("core.") or k == "Utils"]:
            del sys.modules[k]               # RAFT-Stereo also has a package called "core" (a regular package,
        sys.path[:] = [p for p in sys.path if "raft_stereo" not in p]   # which would win over this namespace one)
        sys.path.insert(0, os.path.join(M, "foundation_stereo"))
        for name in ("open3d", "trimesh"):      # only used by its point-cloud output; see MODELS.md
            sys.modules.setdefault(name, types.ModuleType(name))
        from omegaconf import OmegaConf
        from core.foundation_stereo import FoundationStereo as FS
        d = os.path.join(M, "foundation_stereo", "pretrained_models", model)
        cfg = OmegaConf.load(os.path.join(d, "cfg.yaml"))
        cfg.setdefault("vit_size", "vitl")
        net = FS(cfg)
        ck = torch.load(os.path.join(d, "model_best_bp2.pth"), map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        self.net, self.s = net.to(DEV).eval(), s
        self.name = f"FoundationStereo {'ViT-L' if cfg.vit_size == 'vitl' else 'ViT-S'} (1/{round(1/s)})"

    @torch.no_grad()
    def disparity(self, L, R):
        a, b = [cv2.resize(x, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA) for x in (L, R)]
        with torch.autocast("cuda", dtype=torch.float16):
            d = self.net.forward(_tensor(a), _tensor(b), iters=32, test_mode=True)
        return d[0, 0].float().cpu().numpy()[: a.shape[0], : a.shape[1]] / self.s, self.s


class DepthAnythingV2:
    name = "Depth Anything V2 metric (indoor, ViT-L)"

    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        d = os.path.join(M, "depth_anything_v2_metric_indoor_large")
        self.proc = AutoImageProcessor.from_pretrained(d)
        self.net = AutoModelForDepthEstimation.from_pretrained(d, torch_dtype=torch.float16).to(DEV).eval()

    @torch.no_grad()
    def depth(self, L, f_px):
        inp = self.proc(images=L[..., ::-1].copy(), return_tensors="pt").to(DEV)
        inp = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in inp.items()}
        d = self.net(**inp).predicted_depth[0].float().cpu().numpy()
        return cv2.resize(d, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)


class DepthPro:
    """Depth Pro predicts its own focal length; depth scales linearly with it, so we also return the depth
    rescaled to the calibrated focal length (depth * f_true / f_pred)."""
    name = "Depth Pro"

    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        d = os.path.join(M, "depth_pro")
        self.proc = AutoImageProcessor.from_pretrained(d)
        self.net = AutoModelForDepthEstimation.from_pretrained(d, torch_dtype=torch.float16).to(DEV).eval()

    @torch.no_grad()
    def depth(self, L, f_px):
        inp = self.proc(images=L[..., ::-1].copy(), return_tensors="pt").to(DEV)
        inp = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in inp.items()}
        out = self.net(**inp)
        out.predicted_depth = out.predicted_depth.float()
        if getattr(out, "field_of_view", None) is not None:
            out.field_of_view = out.field_of_view.float()
        pp = self.proc.post_process_depth_estimation(out, target_sizes=[L.shape[:2]])[0]
        d = pp["predicted_depth"].float().cpu().numpy()
        f_pred = float(pp["focal_length"])
        return d, d * f_px / f_pred, f_pred


def sample(grid, s, u, v):
    """Bilinear sample of a downscaled grid at full-resolution pixel coordinates (arrays u, v)."""
    x = np.asarray(u, np.float32) * s
    y = np.asarray(v, np.float32) * s
    return cv2.remap(grid.astype(np.float32), x.reshape(1, -1), y.reshape(1, -1), cv2.INTER_LINEAR,
                     borderValue=np.nan).ravel()

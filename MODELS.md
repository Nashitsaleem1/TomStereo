# Models used by the scripts

Only pretrained weights from each project's official release; nothing is trained here. Cite each model's paper
(keys in `refs.bib`) and give its licence in the paper's Code Availability section.

| Folder | Model | Source and version | File, SHA-256 | Licence | Used for |
|---|---|---|---|---|---|
| `yolo11n.pt` | YOLO11n, COCO | github.com/ultralytics/assets, release v8.3.0 | 5,613,764 bytes, `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | AGPL-3.0 | person scan (privacy) |
| `yolo11s.pt` | YOLO11s, COCO | github.com/ultralytics/assets | 19,313,732 bytes, `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` | AGPL-3.0 | second person scan (privacy) |
| `best.pt` | YOLOv10s, 3 ripeness classes (unripe, semi-ripe, fully-ripe) | trained in our earlier work on tomatOD and Laboro Tomato | 16,520,123 bytes, `1cfc4924a6b119bdd2e0b2d1cf750600d6c8deea2edd4fe5e4ea6c7340797662` | not yet stated | stage B, ripeness detector (not in this repository) |
| `depth_anything_v2_metric_indoor_large/` | Depth Anything V2, metric, indoor (Hypersim), ViT-L | huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf, commit d2fc6a93601a | model.safetensors 1.34 GB, `04d3295ff4f9cbee72b8998a85930fe870b45ba4431e7af47415fbded02388ca` | CC BY-NC 4.0 (Large model; check the model card) | stage E, size from one camera |
| `depth_pro/` | Depth Pro (Apple) | huggingface.co/apple/DepthPro-hf, commit de816c8ce716 | model.safetensors 1.90 GB, `9c6811e3165485b9a94a204329860cb333a79877e757eb795a179a4ea34bbcf7` | apple-amlr (research only) | stage E |
| `raft_stereo/` | RAFT-Stereo, code + 5 weight files | github.com/princeton-vl/RAFT-Stereo, commit 6e93ed2169bd; weights from the repo's `download_models.sh` (Dropbox models.zip) | see below | MIT | stage D, learned stereo |
| `foundation_stereo/` | FoundationStereo, code + 2 models | github.com/NVlabs/FoundationStereo, commit 6e8806816b53; weights from the Google Drive folder linked in its README | see below | NVIDIA Source Code License, research (non-commercial) only | stage D, learned stereo |

RAFT-Stereo weights (`raft_stereo/weights/`):
- raftstereo-middlebury.pth `d22e84c0e431bf31d7cc66902c40601859eb40b35ef7f4399ea81276c2915819` (used first: trained for high-resolution real scenes)
- raftstereo-eth3d.pth `9ea862904b5bf097a5265ca0469d06a7c3ad33c27e94cb45935109562e0a80ec`
- raftstereo-sceneflow.pth `ba75bdcb379b4c3942d1e714565d0e66e6b2450a3da8129f54073302d67e0a6d`
- raftstereo-realtime.pth `bf296740354438cdb318e3873117d2c742de1f95881e42047c7d608368930489`
- iraftstereo_rvc.pth `7962ad5946287bebeb4630dafbd862babcd6d90ac5ebfa53bfe375bf285e26e2`

FoundationStereo weights (`foundation_stereo/pretrained_models/`):
- 23-51-11 (ViT-large, best) model_best_bp2.pth 3.30 GB `60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1`
- 11-33-40 (ViT-small, faster) model_best_bp2.pth 0.79 GB `8d7850b9dc68d1366722a02a39745704b1db41471211be6abd93ef463727e6be`

## Load test (10 Dec, one pair of 10 Mar 2026 13:45, rectified with results/calib/final/dec_mar_p13.npz)
| Model | Result | GPU memory |
|---|---|---|
| RAFT-Stereo (middlebury), 1/4 size | median depth 1.92 m, all pixels valid | 0.6 GB |
| Depth Anything V2 metric indoor L | median depth 2.29 m | 1.0 GB |
| Depth Pro | median 3.84 m with its own focal-length guess (4,515 px against the true 2,535 px); about 2.2 m once the true focal length is used. In stage E give it the calibrated focal length and say so. | 3.9 GB |
| FoundationStereo 11-33-40 (ViT-S), 1/4 size | median depth 1.94 m, all pixels valid | 1.9 GB |
| FoundationStereo 23-51-11 (ViT-L), 1/4 size | median depth 1.94 m, all pixels valid | 3.1 GB |

For comparison, the wall board in that period is 2.00-2.06 m away (results/calib/board_check.csv; the "about 1.7 m" written here on 10 Dec used the pre-correction calibration). The depths in this table come from the load test on 10 Dec, before the 14 Dec calibration correction (true baseline 188.8 mm plus a disparity offset, results/calib/CALIBRATION.md).
Loading `.pth` files: use `torch.load(..., weights_only=True)` where the checkpoint allows it (RAFT-Stereo does).

## Running FoundationStereo here
- Packages installed 10 Dec (approved): einops 0.8.2, omegaconf 2.4.0 (pip, PyPI).
- Its `Utils.py` imports open3d and trimesh only for point-cloud output; open3d has no Python 3.13 build. Put empty
  stand-in modules in `sys.modules` for both before importing `core.foundation_stereo`.
- If `cfg.yaml` has no `vit_size`, use `vitl` (as the official `scripts/run_demo.py` does); 11-33-40 says `vits`.
- Load with `torch.load(..., weights_only=False)` (the checkpoint stores more than tensors; source: NVIDIA's own
  release) and `net.load_state_dict(ck["model"])`.

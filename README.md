# TomStereo code

Code for the greenhouse tomato stereo time-lapse dataset **TomStereo**: it builds the release tables, the stereo
calibration of every camera period, the machine-generated model outputs and the figures of the data paper.

- Dataset (Zenodo, CC BY 4.0): DOI to be added
- Data paper: *Scientific Data*, in preparation
- Labelling tool for the dataset: https://github.com/Nashitsaleem1/stereo-fruit-labeller

The images are **not** in this repository; download them from Zenodo. `docs/dataset_README.md` is the README that ships
with the dataset (file layout, columns, flags, known issues).

## Requirements
Python 3.13.1, OpenCV 4.12.0, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.1, PyTorch 2.11.0 (CUDA 12.8), ultralytics 8.3.218,
einops 0.8.2, omegaconf 2.4.0, matplotlib. Third-party model weights are listed in `MODELS.md` with source, version,
licence and SHA-256; they are not included and keep their own licences (some are non-commercial or research-only).

**Paths.** The scripts were run on the original capture archive, and the paths at the top of each script point to it
(for example `fig_common.py`, `scan_archive.py`, `scan_autumn.py`). Change them to your own copy before running.

## Scripts (`scripts/`)
Each script has a header that states its purpose, inputs and outputs.

| Step | Scripts |
|---|---|
| Frame scanning and pairing | `scan_archive.py`, `scan_autumn.py` |
| Person screening (privacy) | `scan_people.py`, `make_person_review.py`, `scan_people2.py`, `sample_people_check.py` |
| Exposure flags | `make_exposure_flags.py` |
| Camera-move detection | `find_camera_moves.py` |
| Calibration | `calib_matches.py`, `calib_periods.py`, `calib_board.py`, `calib_pairs.py`, `calib_finalize.py`, `calib_scale_check.py`, `calib_lens_board_check.py` |
| Frames for counts by eye / labelling | `pick_label_days.py`, `make_label_pool.py` |
| Model outputs (stages B to E) | `stage_b_detect.py`, `stage_c_size.py`, `stage_c_tracks.py`, `stage_d_board.py`, `stage_e_mono.py`, `rerun_periods.py`, `run_baselines.sh` |
| Checks quoted in the paper | `validation_extras.py` |
| Release | `release_summary.py`, `build_release.py` (`--zip` writes the Zenodo upload) |
| Figures | `make_fig_release.py`, `make_fig_day.py`, `make_fig_growth.py`, `make_fig_calib.py`, `make_baseline_figs.py`, `make_fig_coverage.py`, `make_figure_candidates.py`, `apply_figure_choices.py` |
| Shared modules | `bl_common.py`, `bl_models.py`, `fig_common.py` |

Stage B and stage C use the tomato sizing tool and the YOLOv10s detector (`best.pt`) of our earlier conference work;
they are not in this repository yet.

## Licence
MIT (see `LICENSE`). The dataset itself is CC BY 4.0. Third-party model weights keep their own licences (`MODELS.md`).

## Citation
See `CITATION.cff`.

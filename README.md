# Fine-Grained Cross-View Localization: Lateral Is Easy, Longitudinal Is Hard — code release

Code for every result in the slides (Colin Wang, Yuzhang Chen). **Code only**: no data, checkpoints or run outputs.

## Requirements
- Official GeoFlow (CVPR 2026), unmodified: https://github.com/AyeshAbuLehyeh/GeoFlow at commit
  `a2bff68c6361ff1b510400250d2d8fef194a3018` (cloned by `00_common/colab_setup.sh`; every run checks `git diff` is empty).
- Section 03 clones FG2 `b3d17c0`, Loc2 `2bdb09a`, Depth-Anything-V2 `a561b84` and downloads the authors' released weights.
- Google Colab (L4 or A100) with Google Drive, or any Linux GPU machine with the same layout (see `00_common/env.sh`).
- No AMP / TF32 matmul / torch.compile anywhere (results are FP32).

## Layout and how to run
Copy all files of the sections you need (plus `00_common`) into one flat directory, set the paths in `env.sh`, then follow the
section's notebook or run its `run_*.sh` with `SMOKE=1` first. A file may appear in several sections (shared helpers).


## Slide → code → numbers

| slide | result | section / entry | notes |
|---|---|---|---|
| 4 | GeoFlow reproduction: cross-area 8.34 m (paper 8.42), same-area 0.81 m | 01 `train_repro.py`, `eval_irs.py` | 200 epochs FP32, batch 80 = 4 × 20; IRS a0.5 N10 R5 |
| 6 | Aerial-only keeps 91–99 % of the lateral and 33–42 % of the longitudinal gain | 02 `run_aerial_only.sh` (`variants.py`, `compare_runs.py`, `probe_ground.py`) | aerial-only retrained 50 epochs, compared at matched epochs |
| 7 | Where each model looks | **see "Not located" below** | |
| 8 | Lateral / longitudinal R@1m of six methods | 01 (GeoFlow row); other rows from the papers | |
| 9 | Seen-in-training vs same-area vs cross-area | 01 `eval_irs.py`; **training-frame evaluation: see "Not located"** | |
| 10 | Strip readout / matching heatmap ±0.05 m; dense head 7.52 → 8.53 m | 04 `run_g.sh` (G0/G1/G2), `run_d.sh` (D1) | from epoch_050 of the reproduction run |
| 11 | Video majority vote → adaptation: same-area lon 0.69 → 0.39 m, cross-area 7.40 → 3.54 m | 05 `run_v.sh` (stage A), `run_v2.sh` (round-0 teacher), `run_t1ad.sh`, `run_t2ad.sh` (B1) | transductive: labels from the area's own video + OXTS trajectory, inference single pair |
| 12 | Adapting one area does not help the other (0.69 → 1.79 m; 7.40 → 7.37 m) | 05 `t2ad_eval.py` (parts A and C) | |
| 13 | Longitudinal error vs distance to the nearest anchor ahead | 06 `anchor_diag.py` via `run_o.sh` / `report_o.py` | OSM snapshot from OrienterNet |
| (extra) | FG2 / Loc2 with a grey ground image → ~14 m (centre guess 15.33) | 03 `run_extgrey.sh` | real-image rows = published numbers |


## Sections

### 00_common — Environment, data extraction, shared helpers

Files: `README.md`, `check_data.py`, `colab_migrate_upload.sh`, `colab_setup.sh`, `env.sh`, `gpu_keepalive.py`

### 01_geoflow_reproduction — Slide 4 / Obs. 2 / Obs. 3: GeoFlow reproduction (official code, unmodified) and IRS evaluation

Files: `eval_irs.py`, `probe_batch.py`, `train_repro.py`, `variants.py`

Notebooks: `colab_geoflow.ipynb`

### 02_obs1_ground_image — Obs. 1: aerial-only retrain, ground-image swap / grey probe

Files: `check_data.py`, `colab_migrate_upload.sh`, `colab_setup.sh`, `compare_runs.py`, `env.sh`, `eval_irs.py`, `probe_ground.py`, `run_aerial_only.sh`, `stage_data.sh`, `train_repro.py`, `variants.py`

### 03_obs1_fg2_loc2_grey — Obs. 1 (extra): released FG2 / Loc2 checkpoints with a grey ground image

Files: `VERSION_EXTGREY.txt`, `check_data.py`, `colab_migrate_upload.sh`, `colab_setup.sh`, `env.sh`, `ext_ckpt.py`, `ext_eval.py`, `ext_report.py`, `loc2_depth.py`, `mmcv_shim_ffn.py`, `mmcv_shim_msda.py`, `run_extgrey.sh`

Notebooks: `colab_extgrey.ipynb`

### 04_step1_remove_pooling — Method step 1: strip readout (G1), matching heatmap (G2), dense heatmap head (D1)

Files: `calib_common.py`, `calib_eval.py`, `calib_train.py`, `check_data.py`, `colab_migrate_upload.sh`, `colab_setup.sh`, `compare_g.py`, `dense_head.py`, `env.sh`, `eval_d.py`, `eval_g.py`, `eval_irs.py`, `g_model.py`, `pairs.py`, `report_d.py`, `run_d.sh`, `run_g.sh`, `stage_data.sh`, `train_d.py`, `train_g.py`, `variants.py`

### 05_step2_video_vote_adaptation — Method step 2 + conclusion: stage-A student, video majority-vote teacher (V2 round 0), transductive adaptation on same-area (t1ad) and cross-area (T2AD), forgetting check

Files: `VERSION_T1AD.txt`, `VERSION_T2AD.txt`, `VERSION_V1.txt`, `VERSION_V2.txt`, `anchor_diag.py`, `aniso_head.py`, `axis_head.py`, `axis_infer.py`, `calib_common.py`, `calib_eval.py`, `calib_train.py`, `check_data.py`, `colab_migrate_upload.sh`, `colab_setup.sh`, `curriculum.py`, `dense_head.py`, `diag1_fit.py`, `diag2_probe.py`, `diag_axes.py`, `diag_common.py`, `env.sh`, `eval_d.py`, `eval_v.py`, `fuse_trajectory.py`, `fusion_noise.py`, `gpu_aug.py`, `osm_dataset.py`, `osm_model.py`, `osm_raster.py`, `pairs.py`, `report_v.py`, `report_v1c.py`, `run_t1ad.sh`, `run_t2ad.sh`, `run_v.sh`, `run_v1c.sh`, `run_v2.sh`, `stage_b.py`, `t1ad_eval.py`, `t1ad_fit.py`, `t2ad_eval.py`, `t2ad_priors.py`, `t2ad_teacher.py`, `teachers_infer.py`, `train_d.py`, `train_srconly.py`, `train_v.py`, `train_v2.py`, `v1c_budget.py`, `v1c_checks.py`, `v1c_eval.py`, `v1c_fuse.py`, `v1c_prep.py`, `v1c_stage.py`, `v1c_stageA.py`, `v1d_lib.py`, `v1d_stage.py`, `v2_checks.py`, `v2_eval.py`, `v2_teacher.py`, `v2s0_checks.py`, `v2s0_prep.py`, `v2s0_report.py`, `v2s0_rollouts.py`, `v2s0_votes.py`, `v2s0b_priors.py`, `v2s0b_rollouts.py`, `v2s0b_votes.py`, `v_budget.py`, `v_cache.py`, `v_checks.py`, `v_common.py`, `v_frames.py`, `v_specs.py`, `v_units.py`

Notebooks: `colab_v1.ipynb`, `colab_v2.ipynb`, `colab_t1ad.ipynb`, `colab_t2ad.ipynb`

### 06_why_hard_anchor_strata — Slide 13: longitudinal error by distance to the nearest anchor / intersection (OSM)

Files: `anchor_diag.py`, `calib_common.py`, `calib_eval.py`, `calib_train.py`, `check_data.py`, `colab_migrate_upload.sh`, `colab_setup.sh`, `dense_head.py`, `env.sh`, `eval_d.py`, `eval_o.py`, `osm_dataset.py`, `osm_model.py`, `osm_raster.py`, `pairs.py`, `report_d.py`, `report_o.py`, `run_o.sh`, `stage_data.sh`, `train_d.py`, `train_o.py`

## Not located

- Slide 7 (where each model looks) and the seen-in-training evaluation of slide 9 were not matched to a script by name; add them with `--extra file1,file2` and re-run.
- Entry files listed for a section but absent from the bundle: 01_geoflow_reproduction: run_repro*.sh, run.sh

## Provenance
Files are the versions in the Colab bundle at release time (later kits superseded earlier versions of shared helpers; they keep the earlier code paths, e.g. `t1ad_fit.py` without `--split` reproduces the same-area run bit for bit). `MANIFEST.json` lists sha256 of every file.


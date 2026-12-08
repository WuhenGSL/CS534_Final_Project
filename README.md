# CS534 Final Project — code


| folder | slides |
|---|---|
| `00_common` | Environment and data setup used by all parts |
| `01_geoflow_reproduction` | p. 4 GeoFlow reproduction (8.34 m cross-area, 0.81 m same-area); GeoFlow numbers on p. 8–9 |
| `02_obs1_ground_image` | p. 5–6 Observation 1: aerial-only retrain (lateral 91–99 % / longitudinal 33–42 % kept) |
| `03_obs1_fg2_loc2_grey` | Observation 1, extra: FG2 / Loc2 with a grey ground image |
| `04_step1_remove_pooling` | p. 10 Method step 1: strip readout, matching heatmap, dense heatmap head |
| `05_step2_video_vote_adaptation` | p. 11 Method step 2: video majority vote, then adapt (0.69 → 0.39 m, 7.40 → 3.54 m); p. 12 conclusion (1.79 m / 7.37 m) |
| `06_why_hard_anchor_strata` | p. 13 longitudinal error vs distance to the nearest anchor ahead |
| `07_extra` | p. 7 where each model looks; p. 9 seen-in-training evaluation (only if added) |

Run: copy `00_common` and the folder you need into one directory, set the paths in `env.sh`, then run the folder's `run_*.sh` (start with `SMOKE=1`).

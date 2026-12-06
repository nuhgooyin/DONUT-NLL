# Quick checks on the released checkpoint (2026-11-16)

Inference-only pilots behind the "Quick checks" section of the improvement catalogue. They ran on a laptop CPU
on the 286 processed validation scenes of the first validation shard, with the released checkpoint. They measure
position likelihood and closest-mode error at 3, 5 and 8 s, not policy mAP. Paths assume the repo is mounted at
`$HOME/mnt/DONUT-NLL` and results go to `$HOME/work`.

| Script | What it does |
|---|---|
| `cap_count.py LO HI` | Counts how often RoadAttention's 100-token cap per polygon cuts agents off from nearby polygons. |
| `cap_pilot.py LO HI` | Runs the model with the cap (index order, as the GPU kernel) and without it on the affected scenes. Needs `cap_sel.pkl` (scene list built from `cap_count.py` output). |
| `cap_analyze.py` | Paired comparison of the two runs for affected and unaffected targets. |
| `calib_pilot.py LO HI` | Saves mixture parameters and ground-truth errors per target and horizon. |
| `calib_fit.py` | Fits spread multipliers and a weight temperature on half the scenes, scores the other half. |
| `crop_pilot.py LO HI DIST` | Same as `calib_pilot.py` with `RemoveDistantPolygons(max_dist=DIST)`. |
| `crop_analyze.py` | Compares 30 m against 60 m. |

## Added while writing the catalogue

| Script | What it does |
|---|---|
| `pipeline_checks.py LO HI` | Counts behind A2, A5, A6, A7 and A11: lane anchors beyond 50 m, incomplete histories, driveways, removed parked agents. |
| `gap_pilot.py SPLIT LO HI` | Position likelihood of the released model on training against validation scenes (section C), and the proposer-refiner mix (E13). |
| `time_pipeline.py LO HI` | CPU timing of the transform, the forward pass and sampling as `sample_donut_nll.py` does it (H4). |
| `tl_check.py` | How often a traffic-light state changes within the 1.1 s of history, from raw validation shard 0 (B2). Uses `womd.py`, a small TFRecord reader. |

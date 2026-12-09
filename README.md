# Motion Prediction on Waymo Open Motion Dataset

Course - CSC490H5F: Machine Learning for Vision (Group 3)

## Team

- Andrew Xing
- Dan Nguyen
- Prem Patel
- Arjun Jayakrishna

## Project Overview

This project reproduces DONUT-NLL (Knoche et al., ECCV 2026) on the Waymo Open Motion Dataset and tests four extensions: distance-based map-neighbour selection, horizon-averaged confidence, a trajectory smoothness regularizer, and a learned pair picker for joint (two-agent) prediction. Results are in the final report.

Baseline code: https://github.com/MKnoche/DONUT-NLL

## Where things are

| Part | Location | Documentation |
|---|---|---|
| Single-agent: map-neighbour fix, horizon-averaged confidence and other single-agent experiments | Branch [`single_agent_task_experiments`](https://github.com/nuhgooyin/DONUT-NLL/tree/single_agent_task_experiments): `patches/`, `experiments/`, `slurm/tradie_tune.patch` | `EXPERIMENTS.md`, `CLUSTER_RUNBOOK.md` |
| Activation checkpointing for social attention | `modules/donut_net.py` | `EXPERIMENTS.md` (Experiment 0003) |
| Smoothness regularizer | `predictors/donut_nll.py` (`lambda_smooth`), `waymo_validation_metrics.py`, `compare_smoothness.py` | `SMOOTHNESS_EXPERIMENT.md`|
| Joint prediction: learned pair picker and joint grader | `multi-agent/` | `multi-agent/README.md` |

Each single-agent change is a patch file applied to the released code by the job scripts in `experiments/` on that branch.

## Dataset

Waymo Open Motion Dataset (WOMD): https://waymo.com/open/

The dataset is not included in this repository and must be downloaded separately under Waymo's terms. No Waymo data, predictions or model checkpoints are included.

## Evaluation

All results are on the Waymo validation set. Single-agent results use the official WOMD motion metrics (mAP, Soft mAP, miss rate and minFDE), and joint results use their multi-agent versions, the joint miss rate and joint Soft mAP.
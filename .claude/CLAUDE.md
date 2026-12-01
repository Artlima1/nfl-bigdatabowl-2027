# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

NFL Big Data Bowl 2027 (Kaggle) analysis. The goal is to link WR prospects' NFL Combine movement profiles to how they were later used in the NFL, and to find which usage got the most out of each prospect type. The scope is the 106 WRs (`nfl_position == "WR"`) from the 2023–2025 draft classes. The work has three stages, described in [README.md](README.md):

1. **Usage Profile**: done. See [notebooks/UsageProfile.ipynb](notebooks/UsageProfile.ipynb).
2. **Prospect Profile**: in progress. It models movement from tracking with PlayToVec (`PlayToVec/`): tracking → tensor (done), then an encoder trained with masked-frame reconstruction gives one embedding per player × play. A GRU version was trained on Kaggle and evaluated (route separability, combine prediction); the default encoder is now a TCN. [notebooks/PlayToVec.ipynb](notebooks/PlayToVec.ipynb) is the Kaggle driver: clone → preprocess → train → eval.
3. **Prospect → Usage**: not started. It maps prospect profiles to usage profiles and production.

README.md is the write-up of the methodology and results. When an analysis changes the numbers (floors, priors, K, profile stats), update the README's Methodology/Results sections and the figures in `docs/figures/` to match.

## Environment and running

- No build, lint, or test tooling. Each stage has its own top-level folder (`UsageProfile/`, `PlayToVec/`).
- PlayToVec runs as scripts, from any working directory (paths resolve from `PlayToVec/utils/paths.py`). Each skips if its output exists unless given `--force`:
  - `python PlayToVec/preprocess.py`: raw tracking → `data/processed/kinematics/`
  - `python PlayToVec/train.py`: → `data/processed/playtovec/model.pt`, `history.json`. Hyperparameters are **not** CLI flags: they live in the `TrainConfig` dataclass, set explicitly in `main()` (edit there). The CLI only has `--kin-dir --out --device --force --no-wandb`; notebooks can call `main([...], config=TrainConfig(...))`.
  - `python PlayToVec/eval.py`: → `metrics.json`, `embeddings.parquet` in `--out-dir` (default: the checkpoint's folder). `--ckpt` is a local path or `wandb:<artifact>:<alias|version>`, default `wandb:playtovec-model:latest`.
  The scripts' functions can also be imported from notebooks (`from PlayToVec.train import build_model, train`).
- **WandB** ([PlayToVec/utils/wandb_utils.py](PlayToVec/utils/wandb_utils.py)): entity `artlima1-politecnico-di-torino`, project `nfl-bdb-2027`. `train.py` logs per-epoch losses/lr and the `playtovec-model` artifact (aliases `latest`, `tcn`/`gru`); `eval.py` is an `eval` run that consumes the model artifact (lineage) and logs `playtovec-embeddings` (`embeddings.parquet` + `metrics.json`). Auth via `WANDB_API_KEY` (Kaggle secret of that name) or `wandb login`; `--no-wandb` or `WANDB_MODE=disabled|offline` to run without it. Helpers are no-ops on disabled runs.
- Python 3.13 in the conda env `ml` (`~/miniconda3/envs/ml`). Main libraries: pandas, numpy, scipy, scikit-learn, matplotlib, joblib, pyarrow (parquet), kagglehub, torch (CPU), timm, einops, pyyaml. [requirements.txt](requirements.txt) lists them for setting up a GPU machine.
- Raw data comes from `kagglehub.competition_download("nfl-big-data-bowl-2027")` and needs Kaggle credentials. The raw CSVs are not in the repo. `data/*` is gitignored except `.gitkeep`. Notebooks and `preprocess.py` read from the default kagglehub cache (`--data-dir` overrides). The `game_tracking_*.csv` files are large.
- All notebooks live in `notebooks/`. Imports are absolute from the repo root: local notebooks put `..` on `sys.path`, Kaggle notebooks `%cd` into the clone; then e.g. `from PlayToVec.utils import tracking as trk`. `notebooks/UsageProfile.ipynb` still has the old `from utils import ...` lines and needs `from UsageProfile import metrics, usage_profile as up`.

## Architecture

- [UsageProfile/metrics.py](UsageProfile/metrics.py): per-player receiving metrics computed from `player_play.csv` (catch rate by depth, aDOT, slot%, separation, YAC/rec, EPA/target, route distribution, YPRR/TPRR with splits). Most functions take a `by=` grouping, which defaults to `("nfl_id",)`. Pass `("nfl_id", "season")` to get player-season results.
- [UsageProfile/usage_profile.py](UsageProfile/usage_profile.py): the usage-clustering pipeline:
  1. route counts per player-season
  2. bootstrap route floor (`choose_route_floor`)
  3. empirical-Bayes shrinkage (`estimate_dirichlet_alpha` + `shrink_composition` for the route mix and slot%, `stabilization_k` + `shrink_mean` for aDOT)
  4. `UsageFeatures`: CLR → PCA on the route mix, plus z-scored logit(slot%) and aDOT, with block weights route : slot : aDOT = 2 : 1 : 1
  5. KMeans in the notebook

  `UsageFeatures.inverse_transform` maps centroids back to readable units. The fitted `UsageFeatures` and KMeans are needed to assign new player-seasons to the same profiles.
- [PlayToVec/utils/tracking.py](PlayToVec/utils/tracking.py): tracking → tensor. The steps are `load_tracking` → `align_frames` (sort, t = 0 at `ball_snap`, drop pre-snap frames, `frame = round(t / 0.1)`) → `normalize_geometry` (rotate `left` plays 180° so they move toward +x, `dir`/`o` + 180°, snap position at (0, 0)) → `to_tensor`. `build_tracking_series` runs the first three steps for each season. `play_direction` comes from `player_play.csv`, because the tracking files don't have it. `track_index` gives the keys of each tensor row, in tensor order. `load_play_tables`, `check_tensor`, `save_tensor` are the I/O and invariants used by `preprocess.py` and the notebook.
- PlayToVec model and training:
  - [PlayToVec/models/PlayToVec.py](PlayToVec/models/PlayToVec.py): `TCNEncoder` (default: dilated non-causal residual 1D convs, padded frames re-zeroed after every block, masked mean + max pooling) and `GRUEncoder` (packed up to the last valid frame), both taking the mask as an input channel and selected by name via `ENCODERS` / `TrainConfig.encoder`; `MLPFrameDecoder` (embedding + time index → frame), `masked_recon_step` (the loss: MSE on hidden frames, standardized units).
  - [PlayToVec/utils/dataset.py](PlayToVec/utils/dataset.py): split **by game_id** (80/10/10, seed 0, tracks with < 5 frames excluded), per-channel standardization fit on train, `sample_hidden_frames`.
  - [PlayToVec/utils/checkpoint.py](PlayToVec/utils/checkpoint.py): checkpoint stores weights + `model_config` + `data_config` + stats + splits; `load_model` rebuilds without knowing hyperparameters; configs without an `encoder` key are old GRU checkpoints. Kept out of train.py so eval.py can import it (train.py imports eval.py).

## Analysis conventions

These choices are made on purpose; keep them unless asked to change them:
- **The unit of analysis is the player-season**, not the player. Season comes from joining plays to `games.csv`.
- **Filters**: drop plays with `play_nullified_by_penalty != "N"`. For usage, drop preseason (keep `season_type` in `REG`/`POST`). The kinematic tensor **keeps preseason**, because it is still valid movement data, and covers all skill positions (WR, TE, RB, FB, CB, SS, FS, DB).
- **Routes**: WHEEL and ANGLE are merged with FLAT into `FLAT_WHEEL` (`ROUTE_COLLAPSE`).
- Only player-seasons at or above the route floor (125) are used to fit the clusters. Use fixed seeds (`seed=0`, KMeans with 50 restarts).

## Outputs consumed by later stages

`notebooks/UsageProfile.ipynb` writes to `data/processed/usage_profile/`:
- `usage_profile_df.parquet`
- `centroids.parquet` and `centroids.csv`
- `route_lift.csv`
- `usage_model.joblib` (the fitted feature transform and model)
- `metadata.json` (floors, priors, K)

`PlayToVec/preprocess.py` writes `data/processed/kinematics/tracking_tensor.pt` (`notebooks/DataTransformation.ipynb` is the visual version of the same steps). This is a `torch.save` dict with these entries:
- `X`: float32 tensor of shape `(N, 50, 9)`, 132,950 samples, one per player × play
- `mask`: bool tensor of shape `(N, 50)`
- `channels`: `x_rel, y_rel, s, a, dis, dir_sin, dir_cos, o_sin, o_cos`

In this tensor, t = 0 is the snap and the frame rate is 10 Hz. Tracks are zero-padded or truncated to 5 s. The file deliberately stores no metadata for each sample (keys or events), because it will be exported as a dataset.

The same script writes `tracking_index.parquet` (`game_id, play_id, nfl_id` per tensor row), kept separate so the tensor stays metadata-free, and `preprocess_config.json` (seasons, max_len, positions, N).

`PlayToVec/eval.py` writes `embeddings.parquet` (also the `playtovec-embeddings` WandB artifact, the persistent copy): `game_id, play_id, nfl_id, split, z_0..z_{E-1}` for every tensor row (`split` is `excluded` for tracks below `min_frames`). Stage 3 should aggregate these to player-season.

Later stages should load these files instead of recomputing them. Because the clusters overlap (silhouette ≈ 0.17), keep the distance to the centroid or the continuous features alongside the profile label.

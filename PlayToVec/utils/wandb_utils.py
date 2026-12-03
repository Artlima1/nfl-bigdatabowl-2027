"""WandB tracking and artifact helpers shared by train.py and eval.py.

Auth: set WANDB_API_KEY (on Kaggle, from a notebook secret) or run `wandb login` once.
Every helper is a no-op when the run is disabled (`--no-wandb` or WANDB_MODE=disabled),
so the scripts call them without branching.

Checkpoint references accepted by `resolve_ckpt`:
    /path/to/model.pt                         local file, returned as is
    wandb:playtovec-model:latest              artifact in ENTITY/PROJECT (alias or version, e.g. :v3, :tcn)
    wandb:entity/project/playtovec-model:v3   fully qualified
"""

from pathlib import Path

from PlayToVec.utils.paths import MODEL_DIR

ENTITY = "artlima1-politecnico-di-torino"
PROJECT = "nfl-bdb-2027"
MODEL_ARTIFACT = "playtovec-model"
EMB_ARTIFACT = "playtovec-embeddings"
WANDB_PREFIX = "wandb:"


def init_run(job_type: str, config: dict | None = None, enabled: bool = True, **kwargs):
    import wandb

    return wandb.init(entity=ENTITY, project=PROJECT, job_type=job_type, config=config or {},
                      mode=None if enabled else "disabled", **kwargs)


def is_active(run) -> bool:
    return run is not None and not run.disabled


def log_artifact(run, name: str, type: str, files, aliases=("latest",), metadata: dict | None = None):
    """Upload `files` as one artifact version. Returns the artifact (None if the run is disabled)."""
    if not is_active(run):
        return None
    import wandb

    art = wandb.Artifact(name, type=type, metadata=metadata or {})
    for f in files:
        art.add_file(str(f))
    run.log_artifact(art, aliases=list(aliases))
    if not run.offline:
        art.wait()  # resolves the version (e.g. :v3) for the printout; offline runs upload on `wandb sync`
    return art


def _qualified(name: str) -> str:
    return name if name.count("/") == 2 else f"{ENTITY}/{PROJECT}/{name}"


def resolve_ckpt(ref: str, run=None, filename: str = "model.pt") -> tuple[str, str | None]:
    """Local path for a checkpoint reference. Returns (path, artifact_name or None).

    With an active run the artifact goes through run.use_artifact, so WandB records which
    model this run consumed; otherwise it is downloaded through the public API.
    """
    if not ref.startswith(WANDB_PREFIX):
        return ref, None
    name = _qualified(ref[len(WANDB_PREFIX):])
    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    if is_active(run):
        art = run.use_artifact(name)
    else:
        import wandb

        art = wandb.Api().artifact(name)
    root = Path(art.download(root=str(MODEL_DIR / "artifacts" / art.name.replace(":", "_"))))
    return str(root / filename), f"{art.name}"

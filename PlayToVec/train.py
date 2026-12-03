"""Train PlayToVec (TCN or GRU encoder + MLP frame decoder) with masked-frame reconstruction.

    python PlayToVec/train.py                      # skips if the checkpoint already exists
    python PlayToVec/train.py --force --no-wandb   # retrain without WandB

Hyperparameters live in TrainConfig, set in main(); the CLI only handles paths and run control.
From a notebook: main(["--force"], config=TrainConfig(epochs=1)) runs with a custom config.

Reads data/processed/kinematics/ (run preprocess.py first) and writes the best checkpoint
(by val loss) to data/processed/playtovec/model.pt plus history.json. Unless --no-wandb,
the run is tracked in WandB and the checkpoint is logged as the `playtovec-model` artifact
(aliases: latest, <encoder>). See utils/wandb_utils.py.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from os import path
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PlayToVec.eval import evaluate  # noqa: E402
from PlayToVec.models.PlayToVec import masked_recon_step  # noqa: E402
from PlayToVec.utils.checkpoint import _cpu_state, build_from_config, model_config, save_checkpoint  # noqa: E402
from PlayToVec.utils.dataset import make_datasets, make_loader, sample_hidden_frames  # noqa: E402
from PlayToVec.utils.paths import KIN_DIR, MODEL_DIR  # noqa: E402
from PlayToVec.utils.wandb_utils import MODEL_ARTIFACT, init_run, log_artifact  # noqa: E402


@dataclass
class TrainConfig:
    """Everything that defines a training run, other than file paths."""

    # model
    encoder: str = "tcn"          # "tcn" or "gru"
    embed_dim: int = 64
    enc_hidden: int = 128
    dec_hidden: int = 128
    dropout: float = 0.1
    n_blocks: int = 4             # TCN: residual blocks, dilations 1, 2, 4, ...
    kernel_size: int = 3          # TCN: odd conv kernel size
    num_layers: int = 2           # GRU: stacked layers
    bidirectional: bool = True    # GRU
    # optimization
    epochs: int = 30
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    mask_ratio: float = 0.5
    grad_clip: float = 1.0
    patience: int = 5
    # data
    val_frac: float = 0.1
    test_frac: float = 0.1
    min_frames: int = 5
    seed: int = 0

    def enc_kwargs(self) -> dict:
        if self.encoder == "tcn":
            return {"n_blocks": self.n_blocks, "kernel_size": self.kernel_size, "dropout": self.dropout}
        return {"num_layers": self.num_layers, "bidirectional": self.bidirectional, "dropout": self.dropout}

    def data_kwargs(self) -> dict:
        return {"val_frac": self.val_frac, "test_frac": self.test_frac,
                "min_frames": self.min_frames, "seed": self.seed}


def build_model(data: dict, embed_dim: int = 64, enc_hidden: int = 128, dec_hidden: int = 128,
                encoder: str = "tcn", **enc_kwargs):
    """Encoder/decoder sized to the data. Returns (enc, dec, config); keep config for save_checkpoint.

    enc_kwargs go to the encoder class: TCN -> n_blocks, kernel_size, dropout; GRU -> num_layers, bidirectional, dropout.
    """
    cfg = model_config(len(data["channels"]), data["X_norm"].shape[1], embed_dim, enc_hidden, dec_hidden,
                       encoder, **enc_kwargs)
    enc, dec = build_from_config(cfg)
    return enc, dec, cfg


def train(
    enc,
    dec,
    data: dict,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    mask_ratio: float = 0.5,
    grad_clip: float = 1.0,
    patience: int = 5,
    device: str | None = None,
    seed: int = 0,
    verbose: bool = True,
    on_epoch=None,
) -> dict:
    """AdamW + cosine LR, early stopping on val loss. Best weights are restored at the end.

    Validation uses a fixed masking seed every epoch so val losses are comparable.
    `on_epoch(epoch, metrics)` is called after each epoch (used for WandB logging).
    """
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    enc.to(device)
    dec.to(device)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_loader = make_loader(data, "train", batch_size)
    g = torch.Generator().manual_seed(seed)

    history = {"train_loss": [], "val_loss": []}
    best, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(epochs):
        t0 = time.time()
        lr_epoch = opt.param_groups[0]["lr"]
        enc.train()
        dec.train()
        total, n = 0.0, 0
        for x, mask in train_loader:
            x, mask = x.to(device), mask.to(device)
            hidden = sample_hidden_frames(mask, mask_ratio, g)
            loss, _ = masked_recon_step(enc, dec, x, mask, hidden)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            total += loss.item() * len(x)
            n += len(x)
        sched.step()

        val_loss = evaluate(enc, dec, data, "val", mask_ratio, batch_size, device, seed)["loss"]
        history["train_loss"].append(total / n)
        history["val_loss"].append(val_loss)
        if verbose:
            print(f"epoch {epoch + 1:3d}  train {total / n:.4f}  val {val_loss:.4f}", flush=True)
        if on_epoch is not None:
            on_epoch(epoch + 1, {"train_loss": total / n, "val_loss": val_loss,
                                 "lr": lr_epoch, "epoch_time_s": time.time() - t0})

        if val_loss < best - 1e-5:
            best, bad_epochs = val_loss, 0
            best_state = {"enc": _cpu_state(enc), "dec": _cpu_state(dec)}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"early stop at epoch {epoch + 1}, best val {best:.4f}")
                break

    enc.load_state_dict(best_state["enc"])
    dec.load_state_dict(best_state["dec"])
    return history


def main(argv=None, config: TrainConfig | None = None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kin-dir", default=str(KIN_DIR))
    p.add_argument("--out", default=str(MODEL_DIR / "model.pt"))
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true", help="retrain even if the checkpoint exists")
    p.add_argument("--no-wandb", action="store_true", help="don't track the run or upload the model")
    args = p.parse_args(argv)

    if config is None:
        config = TrainConfig(
            encoder="tcn", embed_dim=64, enc_hidden=128, dec_hidden=128, dropout=0.1,
            n_blocks=4, kernel_size=3,           # TCN
            num_layers=2, bidirectional=True,    # GRU
            epochs=30, batch_size=512, lr=1e-3, weight_decay=1e-4,
            mask_ratio=0.5, grad_clip=1.0, patience=5,
            val_frac=0.1, test_frac=0.1, min_frames=5, seed=0,
        )

    if not args.force and path.exists(args.out):
        print(f"{args.out} exists; skipping (use --force to retrain)")
        return

    data = make_datasets(args.kin_dir, **config.data_kwargs())
    splits = {s: len(i) for s, i in data["splits"].items()}
    print(splits)

    enc, dec, model_cfg = build_model(data, config.embed_dim, config.enc_hidden, config.dec_hidden,
                                      config.encoder, **config.enc_kwargs())
    n_params = sum(p.numel() for p in enc.parameters())
    rf = getattr(enc, "receptive_field", None)
    print(f"{config.encoder.upper()} encoder: {n_params:,} params" + (f", receptive field {rf} frames" if rf else ""))

    run = init_run("train", {**asdict(config), "enc_params": n_params, "receptive_field": rf,
                             **{f"n_{s}": n for s, n in splits.items()}}, enabled=not args.no_wandb)
    try:
        history = train(enc, dec, data, epochs=config.epochs, batch_size=config.batch_size, lr=config.lr,
                        weight_decay=config.weight_decay, mask_ratio=config.mask_ratio,
                        grad_clip=config.grad_clip, patience=config.patience, device=args.device,
                        seed=config.seed, on_epoch=lambda epoch, m: run.log({"epoch": epoch, **m}))

        best_epoch = min(range(len(history["val_loss"])), key=history["val_loss"].__getitem__)
        best_val = history["val_loss"][best_epoch]
        run.summary.update({"best_val_loss": best_val, "best_epoch": best_epoch + 1})

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(args.out, enc, dec, data, model_cfg, config.data_kwargs(), history, asdict(config))
        hist_path = path.join(path.dirname(args.out), "history.json")
        with open(hist_path, "w") as f:
            json.dump({"train_config": asdict(config), **history}, f, indent=2)
        print(f"saved {args.out} (best val {best_val:.4f})")

        art = log_artifact(run, MODEL_ARTIFACT, "model", [args.out, hist_path],
                           aliases=["latest", config.encoder],
                           metadata={"best_val_loss": best_val, "encoder": config.encoder,
                                     "embed_dim": config.embed_dim, "enc_params": n_params})
        if art is not None:
            print(f"logged artifact {art.name} -> use --ckpt wandb:{MODEL_ARTIFACT}:latest")
    finally:
        run.finish()


if __name__ == "__main__":
    main()

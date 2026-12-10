#!/usr/bin/env python3
"""Train NFkB network with the same Lightning style as your LV setup."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint


class PENDataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_paths,
        train_params,
        val_paths,
        val_params,
        batch_size_train=512,
        batch_size_val=128,
        num_workers=0,
    ):
        super().__init__()
        self.train_paths = train_paths
        self.train_params = train_params
        self.val_paths = val_paths
        self.val_params = val_params
        self.batch_size_train = int(batch_size_train)
        self.batch_size_val = int(batch_size_val)
        self.num_workers = int(num_workers)

    def setup(self, stage: str | None = None):
        self.train = TensorDataset(self.train_paths, self.train_params)
        self.validation = TensorDataset(self.val_paths, self.val_params)

    def train_dataloader(self):
        return DataLoader(
            self.train,
            batch_size=self.batch_size_train,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self):
        return DataLoader(
            self.validation,
            batch_size=self.batch_size_val,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )


class PENCNN(pl.LightningModule):
    def __init__(
        self,
        input_shape,
        output_shape,
        pen_nr=1,
        con_layers=(25, 50, 100),
        dense_layers=(100, 100, 100),
        lr=1e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.pen_nr = pen_nr
        self.loss = torch.nn.MSELoss()
        d = int(input_shape[1])  # state dimension

        self.conv1 = nn.Conv1d(
            in_channels=input_shape[1],
            out_channels=con_layers[0],
            kernel_size=pen_nr + 1,
            stride=1,
            padding=0,
        )

        self.con_layers = nn.ModuleList()
        in_channels = con_layers[0]
        for out_channels in con_layers[1:]:
            self.con_layers.append(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            in_channels = out_channels

        self.avg_pool = nn.AvgPool1d(
            kernel_size=input_shape[0] - pen_nr,
            stride=1,
            padding=0,
        )

        self.dense_layers = nn.ModuleList()
        in_features = con_layers[-1] + (pen_nr + 1) * d
        for out_features in dense_layers:
            self.dense_layers.append(nn.Linear(in_features, out_features))
            in_features = out_features

        self.dropout = nn.Dropout(p=0.2)
        self.output_layer = nn.Linear(dense_layers[-1], output_shape)

    def forward(self, x):
        original_x = x

        x = self.conv1(x).clamp(min=0)
        for conv_layer in self.con_layers:
            x = conv_layer(x).clamp(min=0)
        x = self.avg_pool(x)
        x = torch.flatten(x, start_dim=1)

        cut_input = original_x.transpose(1, 2)[:, 0 : self.pen_nr + 1, :]
        cut_input_1d = cut_input.reshape(cut_input.shape[0], -1)
        x = torch.cat((x, cut_input_1d), dim=1)

        for dense_layer in self.dense_layers:
            x = dense_layer(x).clamp(min=0)

        x = self.dropout(x)
        x = self.output_layer(x)
        return x

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

    def training_step(self, batch, batch_idx):
        x, y = batch
        output = self(x)
        J = self.loss(output, y)
        self.log("train_loss", J, on_step=False, on_epoch=True, prog_bar=False)
        return J

    def validation_step(self, batch, batch_idx):
        x, y = batch
        output = self(x)
        J = self.loss(output, y)
        self.log("val_loss", J, on_step=False, on_epoch=True, prog_bar=False)


class EpochLogger(pl.Callback):
    def on_validation_epoch_end(self, trainer, _pl_module):
        m = trainer.callback_metrics
        print(
            f"epoch {trainer.current_epoch:4d}"
            f"  train={float(m.get('train_loss', float('nan'))):.6f}"
            f"  val={float(m.get('val_loss', float('nan'))):.6f}",
            flush=True,
        )


def read_x_bin(path: pathlib.Path) -> np.ndarray:
    with path.open("rb") as f:
        hdr = np.fromfile(f, dtype=np.uint64, count=3)
        if hdr.size != 3:
            raise RuntimeError(f"bad x header: {path}")
        n, d, l = [int(v) for v in hdr]
        data = np.fromfile(f, dtype=np.float32, count=n * d * l)
    if data.size != n * d * l:
        raise RuntimeError(f"bad x payload: {path}")
    return data.reshape(n, d, l)


def read_theta_bin(path: pathlib.Path) -> np.ndarray:
    with path.open("rb") as f:
        hdr = np.fromfile(f, dtype=np.uint64, count=2)
        if hdr.size != 2:
            raise RuntimeError(f"bad theta header: {path}")
        n, p = [int(v) for v in hdr]
        data = np.fromfile(f, dtype=np.float32, count=n * p)
    if data.size != n * p:
        raise RuntimeError(f"bad theta payload: {path}")
    return data.reshape(n, p)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train NFkB PEN-CNN in Lightning")
    ap.add_argument("--x-bin", required=True)
    ap.add_argument("--theta-bin", required=True)
    ap.add_argument("--out-dir", default="data/nfkb_full12_abc_nn/lightning")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--train-split", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size-train", type=int, default=512)
    ap.add_argument("--batch-size-val", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--devices", default="1")
    ap.add_argument("--precision", default="32")
    ap.add_argument("--pen-nr", type=int, default=1)
    ap.add_argument("--export-torchscript", action="store_true", default=True)
    ap.add_argument(
        "--no-export-torchscript", action="store_false", dest="export_torchscript"
    )
    ap.add_argument("--torchscript-name", default="nfkb_regressor.pt")
    ap.add_argument("--log-input", action="store_true", default=False)
    ap.add_argument("--clip-input-max", type=float, default=0.0)
    ap.add_argument("--log-target", action="store_true", default=True)
    ap.add_argument("--no-log-target", action="store_false", dest="log_target")
    args = ap.parse_args()

    pl.seed_everything(args.seed, workers=True)

    x = read_x_bin(pathlib.Path(args.x_bin))  # (N, D, L)
    th = read_theta_bin(pathlib.Path(args.theta_bin))  # (N, P)
    if x.shape[0] != th.shape[0]:
        raise RuntimeError("x/theta sample count mismatch")

    # Defensive cleanup for simulated datasets that can contain inf/overflow.
    if not np.isfinite(x).all():
        x = np.nan_to_num(x, nan=0.0, posinf=np.finfo(np.float32).max, neginf=0.0)
    if args.clip_input_max > 0.0:
        x = np.clip(x, 0.0, float(args.clip_input_max))
    if args.log_input:
        x = np.log1p(np.clip(x, 0.0, None))

    if args.log_target:
        if np.any(th <= 0.0):
            raise RuntimeError("log-target requested but theta has non-positive values")
        y = np.log(th)
    else:
        y = th

    paths = torch.from_numpy(x).contiguous().float()  # (N, D, L)
    params = torch.from_numpy(y).contiguous().float()  # (N, P)

    n = int(paths.shape[0])
    idx = int(args.train_split * n)
    train_paths, val_paths = paths[:idx], paths[idx:]
    train_params, val_params = params[:idx], params[idx:]

    datamodule = PENDataModule(
        train_paths,
        train_params,
        val_paths,
        val_params,
        batch_size_train=args.batch_size_train,
        batch_size_val=args.batch_size_val,
        num_workers=args.num_workers,
    )

    d = int(x.shape[1])
    l = int(x.shape[2])
    p = int(th.shape[1])

    net = PENCNN(
        input_shape=(l, d),
        output_shape=p,
        pen_nr=args.pen_nr,
        lr=1e-4,
    )

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=args.patience, mode="min"),
        EpochLogger(),
        ModelCheckpoint(
            monitor="val_loss",
            dirpath=str(out_dir),
            filename="nfkb_pen_best",
            save_top_k=1,
            mode="min",
        ),
    ]

    devices = args.devices
    if isinstance(devices, str) and devices != "auto":
        try:
            devices = int(devices)
        except ValueError:
            pass

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        callbacks=callbacks,
        default_root_dir=str(out_dir),
        accelerator=args.accelerator,
        devices=devices,
        precision=args.precision,
        enable_progress_bar=False,
    )
    trainer.fit(net, datamodule=datamodule)

    best_ckpt = callbacks[2].best_model_path
    if best_ckpt:
        model = PENCNN.load_from_checkpoint(best_ckpt)
    else:
        model = net

    ts_path = out_dir / args.torchscript_name
    model.eval().cpu()
    dummy = torch.zeros(1, d, l, dtype=torch.float32)
    if args.export_torchscript:
        traced = model.to_torchscript(method="trace", example_inputs=dummy)
        traced.save(str(ts_path))

    meta = {
        "x_bin": str(pathlib.Path(args.x_bin)),
        "theta_bin": str(pathlib.Path(args.theta_bin)),
        "n": n,
        "state_dim": d,
        "data_length": l,
        "param_dim": p,
        "train_split": args.train_split,
        "log_input": args.log_input,
        "clip_input_max": args.clip_input_max,
        "log_target": args.log_target,
        "best_checkpoint": best_ckpt,
        "torchscript": str(ts_path) if args.export_torchscript else "",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))

    print("saved_checkpoint=", best_ckpt)
    print("saved_torchscript=", ts_path if args.export_torchscript else "(skipped)")
    print("shape_x=", x.shape)
    print("shape_theta=", th.shape)


if __name__ == "__main__":
    main()

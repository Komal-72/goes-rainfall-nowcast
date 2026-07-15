import argparse
import random
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import (PROC_DIR, PATCH_DIR, MODEL_DIR, BATCH_SIZE,
                    LR, NUM_EPOCHS, GRAD_CLIP, CHECKPOINT_EVERY, SEQUENCE_LEN,
                    RAIN_THRESHOLD_MM, HEAVY_RAIN_MM, LOSS_DETECTION_WEIGHT,
                    LOSS_HEAVY_WEIGHT, DETECTION_TEMP_MM, RAIN_POS_WEIGHT, SEED,
                    GRAD_ACCUM_STEPS)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split

import importlib.util as _ilu

def _imp(stem, alias):
    spec = _ilu.spec_from_file_location(alias, Path(__file__).parent / f"{stem}.py")
    mod = _ilu.module_from_spec(spec); spec.loader.exec_module(mod); return mod

_ds = _imp("03_dataset", "dataset"); GOESConvDataset = _ds.GOESConvDataset
_m  = _imp("04_model",   "model");   build_model     = _m.build_model


# ── losses and metrics ────────────────────────────────────────────────────────

class RainfallNowcastLoss(nn.Module):
    """
    Joint rainfall objective.

    The log regression term keeps extreme RRQPE values numerically stable, while
    the soft occurrence term directly penalises missing pixels above the CSI
    threshold. Without the occurrence term, the model can minimise loss by
    predicting a smooth drizzle field below 1 mm/hr everywhere.
    """
    def forward(self, pred, target):
        log_pred   = torch.log1p(pred)
        log_target = torch.log1p(target)
        weights    = 1.0 + torch.log1p(target)
        weights    = weights + LOSS_HEAVY_WEIGHT * (target >= HEAVY_RAIN_MM).float()
        reg_loss   = (weights * (log_pred - log_target) ** 2).mean()

        rain_target = (target >= RAIN_THRESHOLD_MM).float()
        rain_logits = (pred - RAIN_THRESHOLD_MM) / DETECTION_TEMP_MM
        pos_weight  = torch.full((), RAIN_POS_WEIGHT, device=pred.device)
        det_loss    = nn.functional.binary_cross_entropy_with_logits(
            rain_logits,
            rain_target,
            pos_weight=pos_weight,
        )

        return reg_loss + LOSS_DETECTION_WEIGHT * det_loss


def csi_score(pred, target, threshold_mm=RAIN_THRESHOLD_MM):
    """
    Critical Success Index (CSI / Threat Score) for binary rainfall detection.
    CSI = TP / (TP + FP + FN).  Range [0, 1], higher is better.
    """
    pred_b   = (pred   >= threshold_mm).astype(np.float32)
    target_b = (target >= threshold_mm).astype(np.float32)
    TP = float((pred_b * target_b).sum())
    FP = float((pred_b * (1 - target_b)).sum())
    FN = float(((1 - pred_b) * target_b).sum())
    denom = TP + FP + FN
    return TP / denom if denom > 0 else 0.0


# ── HDF5 dataset (fast alternative to on-the-fly GOESConvDataset) ─────────────

class HDF5Dataset(torch.utils.data.Dataset):
    def __init__(self, h5_path, augment=True):
        import h5py
        self.h5_path = str(h5_path)
        with h5py.File(self.h5_path, "r") as hf:
            self.length = hf["x"].shape[0]
        self.augment = augment

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        import h5py
        with h5py.File(self.h5_path, "r") as hf:
            x = torch.from_numpy(hf["x"][idx])
            y = torch.from_numpy(hf["y"][idx])
        if self.augment and np.random.rand() > 0.5:
            x = torch.flip(x, dims=[-1])
            y = torch.flip(y, dims=[-1])
        return x, y


def split_rain_stats(dataset, indices, threshold=RAIN_THRESHOLD_MM):
    if not hasattr(dataset, "sample_stats"):
        return None
    if not indices:
        return {"samples": 0, "rainy_patches": 0, "wet_fraction": 0.0, "max_rain": 0.0}
    stats = [dataset.sample_stats[i] for i in indices]
    wet = np.array([s["wet_fraction"] for s in stats], dtype=np.float32)
    max_rain = np.array([s["max_rain"] for s in stats], dtype=np.float32)
    return {
        "samples": len(indices),
        "rainy_patches": int((max_rain >= threshold).sum()),
        "wet_fraction": float(wet.mean()) if len(wet) else 0.0,
        "max_rain": float(max_rain.max()) if len(max_rain) else 0.0,
    }


def make_stratified_split(dataset, val_fraction=0.15, seed=42):
    """Split patch samples so train and validation have similar rain presence."""
    if not hasattr(dataset, "sample_stats"):
        n_val = max(1, int(len(dataset) * val_fraction))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(
            dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(seed),
        )
        return train_ds, val_ds, list(train_ds.indices), list(val_ds.indices)

    rng = np.random.default_rng(seed)
    rainy = [i for i, s in enumerate(dataset.sample_stats) if s["max_rain"] >= RAIN_THRESHOLD_MM]
    dry = [i for i, s in enumerate(dataset.sample_stats) if s["max_rain"] < RAIN_THRESHOLD_MM]
    rng.shuffle(rainy)
    rng.shuffle(dry)

    def val_count(n):
        if n <= 1:
            return 0
        return max(1, int(round(n * val_fraction)))

    n_val_rainy = val_count(len(rainy))
    n_val_dry = val_count(len(dry))

    val_idx = rainy[:n_val_rainy] + dry[:n_val_dry]
    train_idx = rainy[n_val_rainy:] + dry[n_val_dry:]
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return Subset(dataset, train_idx), Subset(dataset, val_idx), train_idx, val_idx


def print_split_summary(dataset, train_idx, val_idx):
    train_stats = split_rain_stats(dataset, train_idx)
    val_stats = split_rain_stats(dataset, val_idx)
    if train_stats is None or val_stats is None:
        return

    print("Patch split rain summary:")
    print(f"  train samples       : {train_stats['samples']}")
    print(f"  train rainy patches : {train_stats['rainy_patches']}")
    print(f"  train mean wet frac : {train_stats['wet_fraction'] * 100:.2f}%")
    print(f"  train max rain      : {train_stats['max_rain']:.2f} mm/hr")
    print(f"  val samples         : {val_stats['samples']}")
    print(f"  val rainy patches   : {val_stats['rainy_patches']}")
    print(f"  val mean wet frac   : {val_stats['wet_fraction'] * 100:.2f}%")
    print(f"  val max rain        : {val_stats['max_rain']:.2f} mm/hr")

# ── training ──────────────────────────────────────────────────────────────────

def train(resume=None, use_hdf5=False, epochs=None):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    total_epochs = epochs or NUM_EPOCHS

    # ── dataset ───────────────────────────────────────────────────────────────
    if use_hdf5:
        h5_path = PATCH_DIR / "patches.h5"
        if not h5_path.exists():
            print(f"HDF5 not found at {h5_path}. Run:  python 03_dataset.py --save_hdf5")
            return
        full_ds = HDF5Dataset(h5_path)
    else:
        full_ds = GOESConvDataset(PROC_DIR)

    if len(full_ds) == 0:
        print("No training samples found. Run 01_download_goes.py and 02_preprocess.py first.")
        return

    train_ds, val_ds, train_idx, val_idx = make_stratified_split(full_ds, val_fraction=0.15, seed=42)
    n_train = len(train_ds)
    n_val = len(val_ds)
    print_split_summary(full_ds, train_idx, val_idx)

    # num_workers=0 on Windows: spawn-based multiprocessing can't unpickle
    # datasets loaded via importlib, so keep loading in the main process.
    nw = 0 if sys.platform == "win32" else 2
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=nw, pin_memory=device.type == "cuda")
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=nw, pin_memory=device.type == "cuda")

    print(f"Train: {n_train}  |  Val: {n_val}")

    # ── model + optim ─────────────────────────────────────────────────────────
    model     = build_model().to(device)
    criterion = RainfallNowcastLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=total_epochs)
    scaler    = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    start_epoch = 1
    best_val_loss = float("inf")

    if resume:
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimiser.load_state_dict(ckpt["optimiser"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", best_val_loss)
        print(f"Resumed from epoch {ckpt['epoch']}")

    # ── loop ──────────────────────────────────────────────────────────────────
    epoch_bar = tqdm(range(start_epoch, total_epochs + 1), desc="Epochs", unit="ep")
    for epoch in epoch_bar:
        model.train()
        train_loss = 0.0

        train_bar = tqdm(train_dl, desc=f"  Train {epoch:03d}", leave=False,
                         unit="batch", dynamic_ncols=True)
        n_batches = len(train_dl)
        optimiser.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(train_bar, start=1):
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(x)
                loss = criterion(pred, y)
            # scale down before backward so GRAD_ACCUM_STEPS accumulated
            # gradients approximate the average over those steps, not the sum
            scaler.scale(loss / GRAD_ACCUM_STEPS).backward()

            if step % GRAD_ACCUM_STEPS == 0 or step == n_batches:
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimiser)
                scaler.update()
                optimiser.zero_grad(set_to_none=True)

            train_loss += loss.item()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss /= n_batches

        # ── validation ────────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        csi_vals = []
        pred_ge1 = []
        target_ge1 = []
        pred_max = []
        target_max = []
        pred_chunks = []
        with torch.no_grad():
            for x, y in tqdm(val_dl, desc=f"  Val   {epoch:03d}", leave=False,
                              unit="batch", dynamic_ncols=True):
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    pred = model(x)
                val_loss += criterion(pred, y).item()
                csi_vals.append(csi_score(
                    pred.cpu().numpy(), y.cpu().numpy(),
                    threshold_mm=RAIN_THRESHOLD_MM))
                pred_ge1.append(float((pred >= RAIN_THRESHOLD_MM).float().mean().item()))
                target_ge1.append(float((y >= RAIN_THRESHOLD_MM).float().mean().item()))
                pred_max.append(float(pred.max().item()))
                target_max.append(float(y.max().item()))
                # kept to check whether the whole upper tail is rising, or just
                # the single hardest pixel (pred_max) while everything else stalls
                pred_chunks.append(pred.detach().float().cpu().numpy().ravel())

        val_loss /= len(val_dl)
        csi = float(np.mean(csi_vals))
        p_wet = float(np.mean(pred_ge1))
        y_wet = float(np.mean(target_ge1))
        p_max = float(np.max(pred_max))
        y_max = float(np.max(target_max))
        pred_all = np.concatenate(pred_chunks)
        p95 = float(np.percentile(pred_all, 95))
        p99 = float(np.percentile(pred_all, 99))
        scheduler.step()

        epoch_bar.set_postfix(
            train=f"{train_loss:.4f}", val=f"{val_loss:.4f}",
            CSI=f"{csi:.3f}", wet=f"{p_wet:.3f}", p99=f"{p99:.3f}")
        tqdm.write(f"Epoch {epoch:03d}/{total_epochs}  "
                   f"train={train_loss:.4f}  val={val_loss:.4f}  "
                   f"CSI@{RAIN_THRESHOLD_MM:g}mm={csi:.3f}  "
                   f"pred>=1mm={p_wet*100:.1f}%  target>=1mm={y_wet*100:.1f}%  "
                   f"pred_max={p_max:.2f}  pred_p99={p99:.3f}  pred_p95={p95:.3f}  "
                   f"target_max={y_max:.2f}")

        # ── checkpointing ─────────────────────────────────────────────────────
        if epoch % CHECKPOINT_EVERY == 0 or val_loss < best_val_loss:
            is_best = val_loss < best_val_loss
            ckpt_best_val_loss = min(best_val_loss, val_loss)
            ckpt_path = MODEL_DIR / f"ckpt_epoch{epoch:03d}.pt"
            torch.save({
                "epoch"         : epoch,
                "model"         : model.state_dict(),
                "optimiser"     : optimiser.state_dict(),
                "val_loss"      : val_loss,
                "best_val_loss" : ckpt_best_val_loss,
                "csi"           : csi,
            }, ckpt_path)
            if is_best:
                best_val_loss = ckpt_best_val_loss
                best_path = MODEL_DIR / "best_model.pt"
                torch.save(model.state_dict(), best_path)
                print(f"  new best -> {best_path}")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Best model: {MODEL_DIR / 'best_model.pt'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", default=None, help="Path to checkpoint .pt to resume from")
    p.add_argument("--hdf5",   action="store_true", help="Use pre-extracted HDF5 dataset")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override NUM_EPOCHS for short smoke tests")
    args = p.parse_args()
    train(resume=args.resume, use_hdf5=args.hdf5, epochs=args.epochs)

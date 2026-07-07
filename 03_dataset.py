"""
03_dataset.py
PyTorch Dataset that:
  - Scans data/processed/ for .npz frames
  - Groups consecutive frames into sequences of length SEQUENCE_LEN
  - Extracts PATCH_SIZE × PATCH_SIZE crops centred on deep-convective cells
    (BT13 < BT_CONV_K), with random sampling among candidate centres
  - Returns (input_tensor [T, C, H, W], label_tensor [1, H, W])

Run standalone to pre-extract patches and save as HDF5 for fast training:
    python 03_dataset.py --save_hdf5
"""

import argparse
import importlib.util
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (PROC_DIR, PATCH_DIR, SEQUENCE_LEN, FORECAST_STEPS,
                    PATCH_SIZE, PATCH_STRIDE, BT_CONV_K, CADENCE_MIN)

try:
    import torch
    from torch.utils.data import Dataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[warn] PyTorch not installed — HDF5 extraction still works.")

HAS_H5 = importlib.util.find_spec("h5py") is not None


# ── frame index ───────────────────────────────────────────────────────────────

_TS_RE = re.compile(r"(\d{7})(\d{4})")   # YYYYDDDHHM

def stem_to_dt(stem):
    m = _TS_RE.match(stem)
    if not m:
        return None
    yj, hhmm = m.group(1), m.group(2)
    y   = int(yj[:4])
    doy = int(yj[4:])
    hh  = int(hhmm[:2])
    mm  = int(hhmm[2:])
    return datetime(y, 1, 1) + timedelta(days=doy-1, hours=hh, minutes=mm)


def build_frame_index(proc_dir):
    """Return sorted list of (datetime, Path) tuples for all processed frames."""
    index = []
    for f in sorted(proc_dir.glob("*.npz")):
        dt = stem_to_dt(f.stem)
        if dt:
            index.append((dt, f))
    index.sort(key=lambda x: x[0])
    return index


def build_sequences(frame_index, seq_len, forecast_steps, cadence_min):
    """
    Find consecutive runs of frames separated by cadence_min ± 1 min.
    Returns list of (input_frames [seq_len paths], label_frame path).
    """
    if not frame_index:
        return []

    gap = timedelta(minutes=cadence_min)
    tol = timedelta(minutes=1)

    seqs = []
    n = len(frame_index)
    for i in range(n - seq_len - forecast_steps + 1):
        run = [frame_index[i]]
        ok  = True
        for j in range(1, seq_len + forecast_steps):
            prev_dt, _  = frame_index[i + j - 1]
            curr_dt, fp = frame_index[i + j]
            if abs((curr_dt - prev_dt) - gap) > tol:
                ok = False
                break
            run.append(frame_index[i + j])
        if ok:
            input_frames  = [r[1] for r in run[:seq_len]]
            label_frame   = run[seq_len + forecast_steps - 1][1]
            seqs.append((input_frames, label_frame))
    return seqs


# ── patch extraction ──────────────────────────────────────────────────────────

def find_conv_centres(conv_mask, patch_size, stride):
    """
    Slide a window over conv_mask and return (row, col) patch centres where
    the fraction of deep-convective pixels exceeds 5 %.
    Falls back to random patches if no convective area found.
    """
    H, W = conv_mask.shape
    half  = patch_size // 2
    centres = []

    for r in range(half, H - half, stride):
        for c in range(half, W - half, stride):
            patch = conv_mask[r-half:r+half, c-half:c+half]
            if patch.mean() > 0.05:
                centres.append((r, c))

    if not centres:
        # no convection in this sequence — sample random patches
        rng = np.random.default_rng()
        for _ in range(4):
            r = rng.integers(half, H - half)
            c = rng.integers(half, W - half)
            centres.append((int(r), int(c)))

    return centres


def load_frame(path):
    npz = np.load(path)
    channels = np.stack([
        npz["BT08"],
        npz["BT13"],
        npz["SW_diff"],
    ], axis=0).astype(np.float32)           # (3, H, W)
    conv = npz["conv_mask"].astype(np.uint8)
    rain = npz["RRQPE"].astype(np.float32) if "RRQPE" in npz else None
    return channels, conv, rain


def extract_patch(arr_hw, r, c, patch_size):
    half = patch_size // 2
    if arr_hw.ndim == 2:
        return arr_hw[r-half:r+half, c-half:c+half]
    return arr_hw[:, r-half:r+half, c-half:c+half]   # (C, pH, pW)


# ── PyTorch Dataset ───────────────────────────────────────────────────────────

if HAS_TORCH:
    class GOESConvDataset(Dataset):
        """
        Each item: (x, y)
          x : FloatTensor  (SEQUENCE_LEN, 3, PATCH_SIZE, PATCH_SIZE)
              channels = [BT08, BT13, SW_diff], NaN replaced by channel mean
          y : FloatTensor  (1, PATCH_SIZE, PATCH_SIZE)
              rainfall rate mm/hr at T + FORECAST_STEPS, NaN → 0
        """
        def __init__(self, proc_dir=PROC_DIR, seq_len=SEQUENCE_LEN,
                     forecast_steps=FORECAST_STEPS, patch_size=PATCH_SIZE,
                     patch_stride=PATCH_STRIDE, max_patches_per_seq=4,
                     augment=True):
            self.patch_size = patch_size
            self.augment    = augment
            self.max_pp     = max_patches_per_seq

            index = build_frame_index(proc_dir)
            seqs  = build_sequences(index, seq_len, forecast_steps, CADENCE_MIN)

            # pre-build (seq_idx, centre) pairs
            self.seqs    = seqs
            self.samples = []
            for si, (inp_frames, lbl_frame) in enumerate(seqs):
                # use conv_mask of last input frame to locate patches
                _, conv, _ = load_frame(inp_frames[-1])
                centres = find_conv_centres(conv, patch_size, patch_stride)
                rng = np.random.default_rng(si)
                chosen = rng.choice(len(centres),
                                    size=min(max_patches_per_seq, len(centres)),
                                    replace=False)
                for ci in chosen:
                    self.samples.append((si, centres[ci]))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            si, (r, c) = self.samples[idx]
            inp_frames, lbl_frame = self.seqs[si]

            # ── input sequence ────────────────────────────────────────────────
            seq_patches = []
            for fp in inp_frames:
                ch, _, _ = load_frame(fp)
                patch = extract_patch(ch, r, c, self.patch_size)  # (3, H, W)
                # replace NaN with per-channel nanmean
                for k in range(patch.shape[0]):
                    nans = np.isnan(patch[k])
                    if nans.any():
                        patch[k][nans] = np.nanmean(patch[k]) if not nans.all() else 0.0
                seq_patches.append(patch)

            x = np.stack(seq_patches, axis=0).astype(np.float32)  # (T, 3, H, W)

            # ── label ──────────────────────────────────────────────────────────
            _, _, rain = load_frame(lbl_frame)
            if rain is not None:
                rain_patch = extract_patch(rain, r, c, self.patch_size)
                rain_patch = np.nan_to_num(rain_patch, nan=0.0).astype(np.float32)
                rain_patch = np.clip(rain_patch, 0, 300)
                y = rain_patch[np.newaxis]   # (1, H, W)
            else:
                y = np.zeros((1, self.patch_size, self.patch_size), dtype=np.float32)

            if self.augment:
                x, y = _augment(x, y)

            return torch.from_numpy(x), torch.from_numpy(y)


    def _augment(x, y):
        """Random horizontal/vertical flip and 90° rotation."""
        if np.random.rand() > 0.5:
            x = np.flip(x, axis=-1).copy()
            y = np.flip(y, axis=-1).copy()
        if np.random.rand() > 0.5:
            x = np.flip(x, axis=-2).copy()
            y = np.flip(y, axis=-2).copy()
        k = np.random.randint(0, 4)
        x = np.rot90(x, k=k, axes=(-2, -1)).copy()
        y = np.rot90(y, k=k, axes=(-2, -1)).copy()
        return x, y


# ── HDF5 pre-extraction ───────────────────────────────────────────────────────

def save_as_hdf5(proc_dir=PROC_DIR, out_dir=PATCH_DIR):
    if not HAS_H5:
        print("h5py not installed. Run:  conda install -n vibrio_geoai -c conda-forge h5py")
        return
    import h5py

    if not HAS_TORCH:
        print("PyTorch not installed — loading samples manually.")

    index = build_frame_index(proc_dir)
    seqs  = build_sequences(index, SEQUENCE_LEN, FORECAST_STEPS, CADENCE_MIN)
    print(f"Sequences found: {len(seqs)}")

    out_path = out_dir / "patches.h5"
    n_written = 0

    with h5py.File(out_path, "w") as hf:
        hf.attrs["seq_len"]        = SEQUENCE_LEN
        hf.attrs["forecast_steps"] = FORECAST_STEPS
        hf.attrs["patch_size"]     = PATCH_SIZE

        x_ds = None
        y_ds = None

        for si, (inp_frames, lbl_frame) in enumerate(seqs):
            _, conv, _ = load_frame(inp_frames[-1])
            centres = find_conv_centres(conv, PATCH_SIZE, PATCH_STRIDE)[:4]

            for r, c in centres:
                seq_patches = []
                for fp in inp_frames:
                    ch, _, _ = load_frame(fp)
                    patch = extract_patch(ch, r, c, PATCH_SIZE)
                    for k in range(patch.shape[0]):
                        nans = np.isnan(patch[k])
                        if nans.any():
                            patch[k][nans] = np.nanmean(patch[k]) if not nans.all() else 0.0
                    seq_patches.append(patch)

                x = np.stack(seq_patches, axis=0).astype(np.float32)

                _, _, rain = load_frame(lbl_frame)
                if rain is not None:
                    rp = extract_patch(rain, r, c, PATCH_SIZE)
                    y  = np.nan_to_num(rp, nan=0.0).astype(np.float32)[np.newaxis]
                else:
                    y = np.zeros((1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)

                if x_ds is None:
                    x_ds = hf.create_dataset("x", shape=(0,) + x.shape,
                                             maxshape=(None,) + x.shape,
                                             dtype="float32", chunks=True)
                    y_ds = hf.create_dataset("y", shape=(0,) + y.shape,
                                             maxshape=(None,) + y.shape,
                                             dtype="float32", chunks=True)

                x_ds.resize(n_written + 1, axis=0)
                y_ds.resize(n_written + 1, axis=0)
                x_ds[n_written] = x
                y_ds[n_written] = y
                n_written += 1

            if si % 10 == 0:
                print(f"  seq {si}/{len(seqs)}  patches written: {n_written}")

    print(f"\nSaved {n_written} patches → {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save_hdf5", action="store_true",
                   help="Pre-extract all patches and save to data/patches/patches.h5")
    args = p.parse_args()

    if args.save_hdf5:
        save_as_hdf5()
    else:
        index = build_frame_index(PROC_DIR)
        seqs  = build_sequences(index, SEQUENCE_LEN, FORECAST_STEPS, CADENCE_MIN)
        print(f"Processed frames : {len(index)}")
        print(f"Valid sequences  : {len(seqs)}")
        if seqs:
            print(f"Example          : {seqs[0][0][0].name}  →  {seqs[0][1].name}")

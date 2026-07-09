"""
03_dataset.py
PyTorch Dataset that:
  - Scans data/processed/ for .npz frames
  - Groups consecutive frames into sequences of length SEQUENCE_LEN
  - Builds 128 x 128 candidate patches over the full GOES frame using stride
  - Filters invalid/space-heavy patches
  - Keeps a rain-aware balanced subset of rainy, hard-dry convective, and dry patches
  - Returns (input_tensor [T, C, H, W], label_tensor [1, H, W])

Run standalone to inspect the generated patch index or save HDF5 patches:
    python 03_dataset.py
    python 03_dataset.py --save_hdf5
"""

import argparse
import functools
import importlib.util
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (PROC_DIR, PATCH_DIR, SEQUENCE_LEN, FORECAST_STEPS,
                    PATCH_SIZE, PATCH_STRIDE, BT_CONV_K, CADENCE_MIN,
                    RAIN_THRESHOLD_MM, PATCHES_PER_SEQ, RAINY_PATCHES_PER_SEQ,
                    HARD_DRY_PATCHES_PER_SEQ, RANDOM_DRY_PATCHES_PER_SEQ,
                    MIN_VALID_PATCH_FRACTION, RAIN_PATCH_MIN_WET_FRACTION,
                    CONV_PATCH_MIN_FRACTION)

try:
    import torch
    from torch.utils.data import Dataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("[warn] PyTorch not installed - HDF5 extraction still works.")

HAS_H5 = importlib.util.find_spec("h5py") is not None


# -- frame index ----------------------------------------------------------------

_TS_RE = re.compile(r"(\d{7})(\d{4})")   # YYYYDDDHHM


def stem_to_dt(stem):
    m = _TS_RE.match(stem)
    if not m:
        return None
    yj, hhmm = m.group(1), m.group(2)
    y = int(yj[:4])
    doy = int(yj[4:])
    hh = int(hhmm[:2])
    mm = int(hhmm[2:])
    return datetime(y, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm)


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
    Find consecutive runs of frames separated by cadence_min +/- 1 min.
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
        ok = True
        for j in range(1, seq_len + forecast_steps):
            prev_dt, _ = frame_index[i + j - 1]
            curr_dt, _ = frame_index[i + j]
            if abs((curr_dt - prev_dt) - gap) > tol:
                ok = False
                break
            run.append(frame_index[i + j])
        if ok:
            input_frames = [r[1] for r in run[:seq_len]]
            label_frame = run[seq_len + forecast_steps - 1][1]
            seqs.append((input_frames, label_frame))
    return seqs


# -- patch extraction -----------------------------------------------------------

def grid_centres(shape, patch_size, stride):
    """Return patch centres covering the frame on a regular stride grid."""
    H, W = shape
    half = patch_size // 2
    centres = []
    for r in range(half, H - half + 1, stride):
        for c in range(half, W - half + 1, stride):
            centres.append((int(r), int(c)))
    return centres


FRAME_CACHE_SIZE = 20  # >= SEQUENCE_LEN + 1, so a whole sequence's frames stay resident


@functools.lru_cache(maxsize=FRAME_CACHE_SIZE)
def _load_frame_cached(path_str):
    npz = np.load(path_str)
    channels = np.stack([
        npz["BT08"],
        npz["BT13"],
        npz["SW_diff"],
    ], axis=0).astype(np.float32)           # (3, H, W)
    conv = npz["conv_mask"].astype(np.uint8)
    rain = npz["RRQPE"].astype(np.float32) if "RRQPE" in npz.files else None
    return channels, conv, rain


def load_frame(path):
    # cache is keyed on the string path; frames are large (~500MB) and reused
    # heavily across overlapping sequences and their patches
    return _load_frame_cached(str(path))


def extract_patch(arr_hw, r, c, patch_size):
    half = patch_size // 2
    # .copy(): load_frame's arrays are cached and shared across callers, and
    # some callers (NaN-filling) mutate the returned patch in place
    if arr_hw.ndim == 2:
        return arr_hw[r-half:r+half, c-half:c+half].copy()
    return arr_hw[:, r-half:r+half, c-half:c+half].copy()   # (C, pH, pW)


def score_patch(bt13, conv, rain, r, c, patch_size):
    """Compute lightweight patch stats used for filtering/sampling."""
    bt_patch = extract_patch(bt13, r, c, patch_size)
    conv_patch = extract_patch(conv, r, c, patch_size)
    valid_fraction = float(np.isfinite(bt_patch).mean())
    conv_fraction = float(np.nan_to_num(conv_patch, nan=0).mean())

    if rain is None:
        wet_fraction = 0.0
        max_rain = 0.0
        mean_rain = 0.0
    else:
        rain_patch = extract_patch(rain, r, c, patch_size)
        rain_patch = np.nan_to_num(rain_patch, nan=0.0).astype(np.float32)
        wet_fraction = float((rain_patch >= RAIN_THRESHOLD_MM).mean())
        max_rain = float(rain_patch.max())
        mean_rain = float(rain_patch.mean())

    return {
        "valid_fraction": valid_fraction,
        "conv_fraction": conv_fraction,
        "wet_fraction": wet_fraction,
        "max_rain": max_rain,
        "mean_rain": mean_rain,
        "is_rainy": wet_fraction >= RAIN_PATCH_MIN_WET_FRACTION or max_rain >= RAIN_THRESHOLD_MM,
        "is_convective": conv_fraction >= CONV_PATCH_MIN_FRACTION,
    }


def _take(pool, count, rng, used):
    available = [item for item in pool if item[0] not in used]
    if not available or count <= 0:
        return []
    order = rng.permutation(len(available))[:min(count, len(available))]
    chosen = [available[int(i)] for i in order]
    used.update(item[0] for item in chosen)
    return chosen


def build_balanced_patch_index(inp_frames, lbl_frame, patch_size, patch_stride, rng):
    """
    Generate candidate patches on the full frame, then keep a balanced subset.

    Categories:
      rainy    : label contains >= RAIN_THRESHOLD_MM pixels
      hard dry : convective/cold cloud but little or no rain
      dry      : non-convective dry background, capped so it cannot dominate
    """
    channels, conv, _ = load_frame(inp_frames[-1])
    bt13 = channels[1]
    _, _, rain = load_frame(lbl_frame)

    candidates = []
    for centre in grid_centres(conv.shape, patch_size, patch_stride):
        r, c = centre
        stats = score_patch(bt13, conv, rain, r, c, patch_size)
        if stats["valid_fraction"] < MIN_VALID_PATCH_FRACTION:
            continue
        candidates.append((centre, stats))

    rainy = [(i, centre, stats) for i, (centre, stats) in enumerate(candidates)
             if stats["is_rainy"]]
    hard_dry = [(i, centre, stats) for i, (centre, stats) in enumerate(candidates)
                if not stats["is_rainy"] and stats["is_convective"]]
    dry = [(i, centre, stats) for i, (centre, stats) in enumerate(candidates)
           if not stats["is_rainy"] and not stats["is_convective"]]

    used = set()
    selected = []
    selected.extend(_take(rainy, RAINY_PATCHES_PER_SEQ, rng, used))
    selected.extend(_take(hard_dry, HARD_DRY_PATCHES_PER_SEQ, rng, used))
    selected.extend(_take(dry, RANDOM_DRY_PATCHES_PER_SEQ, rng, used))

    if len(selected) < PATCHES_PER_SEQ:
        any_pool = [(i, centre, stats) for i, (centre, stats) in enumerate(candidates)]
        selected.extend(_take(any_pool, PATCHES_PER_SEQ - len(selected), rng, used))

    selected = selected[:PATCHES_PER_SEQ]
    samples = [(centre, stats) for _, centre, stats in selected]
    summary = {
        "candidates": len(candidates),
        "rainy_candidates": len(rainy),
        "hard_dry_candidates": len(hard_dry),
        "dry_candidates": len(dry),
        "selected": len(samples),
        "selected_rainy": sum(1 for _, stats in samples if stats["is_rainy"]),
        "selected_hard_dry": sum(1 for _, stats in samples if (not stats["is_rainy"] and stats["is_convective"])),
        "selected_dry": sum(1 for _, stats in samples if (not stats["is_rainy"] and not stats["is_convective"])),
    }
    return samples, summary


# -- PyTorch Dataset ------------------------------------------------------------

if HAS_TORCH:
    class GOESConvDataset(Dataset):
        """
        Each item: (x, y)
          x : FloatTensor  (SEQUENCE_LEN, 3, PATCH_SIZE, PATCH_SIZE)
              channels = [BT08, BT13, SW_diff], NaN replaced by channel mean
          y : FloatTensor  (1, PATCH_SIZE, PATCH_SIZE)
              rainfall rate mm/hr at T + FORECAST_STEPS, NaN -> 0
        """
        def __init__(self, proc_dir=PROC_DIR, seq_len=SEQUENCE_LEN,
                     forecast_steps=FORECAST_STEPS, patch_size=PATCH_SIZE,
                     patch_stride=PATCH_STRIDE, augment=True):
            self.patch_size = patch_size
            self.patch_stride = patch_stride
            self.augment = augment

            index = build_frame_index(proc_dir)
            self.seqs = build_sequences(index, seq_len, forecast_steps, CADENCE_MIN)
            self.samples = []
            self.sample_stats = []
            self.sequence_summaries = []

            for si, (inp_frames, lbl_frame) in enumerate(self.seqs):
                rng = np.random.default_rng(si)
                patch_items, summary = build_balanced_patch_index(
                    inp_frames, lbl_frame, patch_size, patch_stride, rng)
                summary["sequence_index"] = si
                self.sequence_summaries.append(summary)

                for centre, stats in patch_items:
                    self.samples.append((si, centre))
                    self.sample_stats.append(stats)

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            si, (r, c) = self.samples[idx]
            inp_frames, lbl_frame = self.seqs[si]

            seq_patches = []
            for fp in inp_frames:
                ch, _, _ = load_frame(fp)
                patch = extract_patch(ch, r, c, self.patch_size)  # (3, H, W)
                for k in range(patch.shape[0]):
                    nans = np.isnan(patch[k])
                    if nans.any():
                        patch[k][nans] = np.nanmean(patch[k]) if not nans.all() else 0.0
                seq_patches.append(patch)

            x = np.stack(seq_patches, axis=0).astype(np.float32)  # (T, 3, H, W)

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
        """Random horizontal/vertical flip and 90 degree rotation."""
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


# -- HDF5 pre-extraction --------------------------------------------------------

def save_as_hdf5(proc_dir=PROC_DIR, out_dir=PATCH_DIR):
    if not HAS_H5:
        print("h5py not installed. Run: conda install -n vibrio_geoai -c conda-forge h5py")
        return
    import h5py

    if not HAS_TORCH:
        print("PyTorch not installed - loading samples manually.")

    ds = GOESConvDataset(proc_dir=proc_dir, augment=False)
    print(f"Sequences found: {len(ds.seqs)}")
    print(f"Patch samples  : {len(ds)}")

    out_path = out_dir / "patches.h5"
    n_written = 0

    with h5py.File(out_path, "w") as hf:
        hf.attrs["seq_len"] = SEQUENCE_LEN
        hf.attrs["forecast_steps"] = FORECAST_STEPS
        hf.attrs["patch_size"] = PATCH_SIZE
        hf.attrs["patch_stride"] = PATCH_STRIDE

        x_ds = None
        y_ds = None

        for i in range(len(ds)):
            x_t, y_t = ds[i]
            x = x_t.numpy().astype(np.float32)
            y = y_t.numpy().astype(np.float32)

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

            if n_written == 1 or n_written % 100 == 0:
                print(f"  patches written: {n_written}/{len(ds)}")

    print(f"\nSaved {n_written} patches -> {out_path}")


def print_dataset_summary():
    index = build_frame_index(PROC_DIR)
    seqs = build_sequences(index, SEQUENCE_LEN, FORECAST_STEPS, CADENCE_MIN)
    print(f"Processed frames : {len(index)}")
    print(f"Valid sequences  : {len(seqs)}")
    if seqs:
        print(f"Example          : {seqs[0][0][0].name} -> {seqs[0][1].name}")

    if HAS_TORCH:
        ds = GOESConvDataset(PROC_DIR, augment=False)
        stats = ds.sample_stats
        wet = np.array([s["wet_fraction"] for s in stats], dtype=np.float32) if stats else np.array([])
        max_rain = np.array([s["max_rain"] for s in stats], dtype=np.float32) if stats else np.array([])
        print(f"Patch samples    : {len(ds)}")
        if len(stats):
            print(f"Rainy patches    : {int((wet > 0).sum())} / {len(stats)}")
            print(f"Mean wet fraction: {float(wet.mean()) * 100:.2f}%")
            print(f"Max patch rain   : {float(max_rain.max()):.2f} mm/hr")
            print("Per-sequence selected patches:")
            for s in ds.sequence_summaries:
                print("  seq {sequence_index:02d}: selected={selected} "
                      "rainy={selected_rainy} hard_dry={selected_hard_dry} dry={selected_dry} "
                      "candidates={candidates}".format(**s))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save_hdf5", action="store_true",
                   help="Pre-extract all selected patches and save to data/patches/patches.h5")
    args = p.parse_args()

    if args.save_hdf5:
        save_as_hdf5()
    else:
        print_dataset_summary()
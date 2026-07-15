"""
02_preprocess.py
For every downloaded L1b triplet (B08, B13, B15) at a given timestamp:
  1. Apply DQF mask  →  invalid pixels become NaN
  2. Convert radiance → brightness temperature (K)
  3. Compute split-window difference  (B15_BT - B13_BT)
  4. Save a 3-channel .npz  [B08_BT, B13_BT, SW_diff]  in data/processed/
     alongside the matched RRQPEF rainfall label.

Usage
-----
    python 02_preprocess.py                  # process all unprocessed raw files
    python 02_preprocess.py --overwrite      # force reprocess
"""

import argparse
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import RAW_DIR, PROC_DIR, GOOD_DQF, USABLE_DQF
from utils.goes_io import load_l1b_band, radiance_to_bt, load_rrqpef


# ── timestamp extraction ───────────────────────────────────────────────────────

_TS_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")

def filename_to_dt(name):
    m = _TS_RE.search(name)
    if not m:
        return None
    y, doy, hh, mm, ss = (int(x) for x in m.groups())
    return datetime(y, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)


def dt_to_stem(dt):
    return dt.strftime("%Y%j%H%M")


# ── core processing ────────────────────────────────────────────────────────────

def apply_dqf(arr, dqf, usable=USABLE_DQF):
    """Zero out pixels whose DQF is not in usable set. Returns float32."""
    out = arr.copy().astype(np.float32)
    out[~np.isin(dqf, list(usable))] = np.nan
    return out


def process_triplet(b08_path, b13_path, b15_path, rr_path, out_dir, overwrite=False):
    dt     = filename_to_dt(b13_path.name)
    stem   = dt_to_stem(dt)
    out_nc = out_dir / f"{stem}.npz"

    if out_nc.exists() and not overwrite:
        return False, stem

    # ── load all three bands ───────────────────────────────────────────────────
    R8,  DQF8,  m8  = load_l1b_band(b08_path)
    R13, DQF13, m13 = load_l1b_band(b13_path)
    R15, DQF15, m15 = load_l1b_band(b15_path)

    # combined quality mask: pixel must be usable in ALL three bands
    bad = (~np.isin(DQF8,  list(USABLE_DQF)) |
           ~np.isin(DQF13, list(USABLE_DQF)) |
           ~np.isin(DQF15, list(USABLE_DQF)))

    # ── convert to BT ─────────────────────────────────────────────────────────
    BT8  = radiance_to_bt(R8,  m8["fk1"],  m8["fk2"],  m8["bc1"],  m8["bc2"])
    BT13 = radiance_to_bt(R13, m13["fk1"], m13["fk2"], m13["bc1"], m13["bc2"])
    BT15 = radiance_to_bt(R15, m15["fk1"], m15["fk2"], m15["bc1"], m15["bc2"])

    BT8[bad]  = np.nan
    BT13[bad] = np.nan
    BT15[bad] = np.nan

    SW_diff = BT15 - BT13   # split-window difference; < −2 K → deep convection

    # deep-convection mask (used downstream for patch centring)
    conv_mask = (BT13 < 240.0).astype(np.uint8)
    conv_mask[bad] = 0

    # ── load rainfall label ────────────────────────────────────────────────────
    rain_arr  = None
    rain_dqf  = None
    if rr_path is not None and rr_path.exists():
        rain_arr, rain_dqf, _ = load_rrqpef(rr_path)
        rain_arr[~np.isin(rain_dqf, list(USABLE_DQF))] = np.nan

    # ── save ──────────────────────────────────────────────────────────────────
    save_dict = {
        "BT08"     : BT8,
        "BT13"     : BT13,
        "SW_diff"  : SW_diff,
        "conv_mask": conv_mask,
        "t_start"  : m13["t_start"],
        "x"        : m13["x"],
        "y"        : m13["y"],
    }
    if rain_arr is not None:
        save_dict["RRQPE"] = rain_arr

    np.savez_compressed(out_nc, **save_dict)
    return True, stem


# ── file matching ──────────────────────────────────────────────────────────────

def match_bands(l1b_dir):
    """
    Group L1b files into (B08, B13, B15) triplets by matching scan-start
    timestamp (within ±1 min tolerance).
    Returns list of (b08_path, b13_path, b15_path, dt) tuples.
    """
    bands = {8: {}, 13: {}, 15: {}}
    for f in sorted(l1b_dir.glob("*.nc")):
        for b in [8, 13, 15]:
            if f"C{b:02d}_" in f.name:
                dt = filename_to_dt(f.name)
                if dt:
                    bands[b][dt] = f

    triplets = []
    for dt, f13 in bands[13].items():
        b8  = min(bands[8].items(),  key=lambda kv: abs((kv[0]-dt).total_seconds()), default=(None,None))[1]
        b15 = min(bands[15].items(), key=lambda kv: abs((kv[0]-dt).total_seconds()), default=(None,None))[1]
        if b8 and b15:
            triplets.append((b8, f13, b15, dt))
    return triplets


def find_label(rr_dir, dt, tolerance_s=360):
    """Find the RRQPEF file closest in time to dt (within tolerance_s seconds)."""
    best, best_gap = None, float("inf")
    for f in rr_dir.glob("*.nc"):
        fdt = filename_to_dt(f.name)
        if fdt is None:
            continue
        gap = abs((fdt - dt).total_seconds())
        if gap < best_gap and gap <= tolerance_s:
            best, best_gap = f, gap
    return best


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    l1b_dir = RAW_DIR / "L1b"
    rr_dir  = RAW_DIR / "RRQPEF"

    if not l1b_dir.exists():
        print(f"No L1b files found in {l1b_dir}. Run 01_download_goes.py first.")
        return

    triplets = match_bands(l1b_dir)
    print(f"Found {len(triplets)} complete B08/B13/B15 triplets.")

    done, skipped = 0, 0
    for b8, b13, b15, dt in triplets:
        rr = find_label(rr_dir, dt) if rr_dir.exists() else None
        if rr is None:
            print(f"  [warn] no RRQPEF label for {dt}  (label-free mode)")

        is_new, stem = process_triplet(b8, b13, b15, rr, PROC_DIR, args.overwrite)
        if is_new:
            print(f"  processed -> {stem}.npz")
            done += 1
        else:
            skipped += 1

    print(f"\nDone.  {done} processed,  {skipped} skipped (already exist).")


if __name__ == "__main__":
    main()

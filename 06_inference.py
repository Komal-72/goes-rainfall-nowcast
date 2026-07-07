"""
06_inference.py
Run the trained model on a sequence of preprocessed frames and produce a
rainfall rate forecast map + optional visualisations.

Usage
-----
    # latest 3-hour window from processed frames
    python 06_inference.py --model models/best_model.pt

    # specific timestamp (uses frames ending at this time)
    python 06_inference.py --model models/best_model.pt --end 2026-05-05T11:00
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (PROC_DIR, OUTPUT_DIR, SEQUENCE_LEN, FORECAST_STEPS,
                    CADENCE_MIN)
import importlib.util as _ilu

def _imp(stem, alias):
    spec = _ilu.spec_from_file_location(alias, Path(__file__).parent / f"{stem}.py")
    mod = _ilu.module_from_spec(spec); spec.loader.exec_module(mod); return mod

_ds = _imp("03_dataset", "dataset")
build_frame_index = _ds.build_frame_index
build_sequences   = _ds.build_sequences
load_frame        = _ds.load_frame
stem_to_dt        = _ds.stem_to_dt
build_model       = _imp("04_model", "model").build_model
from utils.visualization import plot_rainfall, plot_sequence_summary

import torch


# ── frame assembly ────────────────────────────────────────────────────────────

def load_sequence_as_tensor(frame_paths, device="cpu"):
    """
    Load a list of preprocessed .npz frame paths into a model-ready tensor.
    Returns: x (1, T, C, H, W),  meta from first frame
    """
    patches = []
    meta    = None
    for fp in frame_paths:
        npz = np.load(fp)
        if meta is None:
            meta = {k: npz[k] for k in ["x", "y", "t_start"] if k in npz}
        ch = np.stack([npz["BT08"], npz["BT13"], npz["SW_diff"]], axis=0).astype(np.float32)
        for k in range(ch.shape[0]):
            nans = np.isnan(ch[k])
            if nans.any():
                ch[k][nans] = np.nanmean(ch[k]) if not nans.all() else 0.0
        patches.append(ch)

    x = np.stack(patches, axis=0)   # (T, C, H, W)
    x = torch.from_numpy(x).unsqueeze(0).to(device)   # (1, T, C, H, W)
    return x, meta


# ── inference ─────────────────────────────────────────────────────────────────

def run_inference(model_path, end_dt=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── load model ────────────────────────────────────────────────────────────
    model = build_model("convlstm").to(device)
    state = torch.load(model_path, map_location=device)
    if "model" in state:        # checkpoint dict
        state = state["model"]
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded model from {model_path}")

    # ── find a valid sequence ─────────────────────────────────────────────────
    index = build_frame_index(PROC_DIR)
    seqs  = build_sequences(index, SEQUENCE_LEN, FORECAST_STEPS, CADENCE_MIN)

    if not seqs:
        print("No valid sequences in data/processed/. Run steps 01 and 02 first.")
        return

    if end_dt is not None:
        # pick the sequence whose last input frame is closest to end_dt
        seq = min(
            seqs,
            key=lambda s: abs((stem_to_dt(s[0][-1].stem) - end_dt).total_seconds()),
        )
    else:
        seq = seqs[-1]   # most recent

    inp_frames, lbl_frame = seq
    input_end_dt = stem_to_dt(inp_frames[-1].stem)
    forecast_dt = input_end_dt + timedelta(minutes=FORECAST_STEPS * CADENCE_MIN)
    print(f"Input  : {inp_frames[0].name}  →  {inp_frames[-1].name}")
    print(f"Forecast target: {forecast_dt.isoformat(timespec='minutes')}")
    print(f"Label  : {lbl_frame.name}")

    # ── run model ─────────────────────────────────────────────────────────────
    x, meta = load_sequence_as_tensor([f for f in inp_frames], device)

    with torch.no_grad():
        pred = model(x)   # (1, 1, H, W)

    pred_np = pred.squeeze().cpu().numpy()   # (H, W)  mm/hr

    # ── build lat/lon grid from first frame's projection ──────────────────────
    lats, lons = None, None
    if meta and "x" in meta and "y" in meta:
        try:
            # reconstruct projection from first raw L1b (if available in metadata)
            # fallback: use x/y directly as pixel indices
            lats_1d = meta["y"].astype(np.float32)
            lons_1d = meta["x"].astype(np.float32)
            lons, lats = np.meshgrid(lons_1d, lats_1d)
        except Exception:
            pass

    # ── save outputs ──────────────────────────────────────────────────────────
    ts = inp_frames[-1].stem
    out_npz = OUTPUT_DIR / f"rainfall_pred_{ts}.npz"
    save_dict = {
        "rainfall_mmhr": pred_np,
        "t_input_end": input_end_dt.isoformat(timespec="minutes"),
        "t_forecast": forecast_dt.isoformat(timespec="minutes"),
        "forecast_lead_min": FORECAST_STEPS * CADENCE_MIN,
    }
    if lats is not None:
        save_dict["lats"] = lats
        save_dict["lons"] = lons
    np.savez_compressed(out_npz, **save_dict)
    print(f"Saved prediction → {out_npz}")

    # ── plots ─────────────────────────────────────────────────────────────────
    if lats is not None:
        plot_rainfall(pred_np, lats, lons,
                      title=f"Predicted Rainfall (mm/hr)  {ts}",
                      save_path=OUTPUT_DIR / f"rainfall_pred_{ts}.png")
        print(f"Saved plot       → {OUTPUT_DIR / f'rainfall_pred_{ts}.png'}")

    # comparison with actual if label has RRQPE
    lbl_npz = np.load(lbl_frame)
    if "RRQPE" in lbl_npz and lats is not None:
        actual = lbl_npz["RRQPE"].astype(np.float32)
        bt_seq = np.array([np.load(f)["BT13"].astype(np.float32) for f in inp_frames])
        plot_sequence_summary(bt_seq, actual, pred_np,
                              save_path=OUTPUT_DIR / f"summary_{ts}.png")
        print(f"Saved summary    → {OUTPUT_DIR / f'summary_{ts}.png'}")

    # ── quick stats ───────────────────────────────────────────────────────────
    print(f"\nPrediction stats:")
    print(f"  min  : {pred_np.min():.2f} mm/hr")
    print(f"  max  : {pred_np.max():.2f} mm/hr")
    print(f"  mean : {pred_np.mean():.2f} mm/hr")
    print(f"  pixels > 1  mm/hr : {(pred_np > 1).mean()*100:.1f} %")
    print(f"  pixels > 10 mm/hr : {(pred_np > 10).mean()*100:.1f} %")
    print(f"  pixels > 50 mm/hr : {(pred_np > 50).mean()*100:.1f} %")

    return pred_np, lats, lons


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to trained model weights (.pt)")
    p.add_argument("--end",   default=None,
                   help="End timestamp for input window e.g. 2026-05-05T11:00")
    args = p.parse_args()

    end_dt = datetime.fromisoformat(args.end) if args.end else None
    run_inference(args.model, end_dt=end_dt)

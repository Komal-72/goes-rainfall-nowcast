import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent
DATA_DIR   = ROOT / "data"
RAW_DIR    = DATA_DIR / "raw"       # downloaded L1b + RRQPEF NetCDF files
PROC_DIR   = DATA_DIR / "processed" # calibrated BT arrays (.npz per frame)
PATCH_DIR  = DATA_DIR / "patches"   # temporal patch dataset (.h5)
MODEL_DIR  = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

for _d in [RAW_DIR, PROC_DIR, PATCH_DIR, MODEL_DIR, OUTPUT_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Satellites / AWS S3 ────────────────────────────────────────────────────────
GOES_BUCKETS = {
    "GOES-18": "noaa-goes18",
    "GOES-19": "noaa-goes19",
}
DEFAULT_SAT = "GOES-18"

# ABI bands used
# Band 8  : 6.2 µm  upper-level water vapour  → jet dynamics, moisture
# Band 13 : 10.3 µm clean IR window            → primary cloud-top BT (day+night)
# Band 15 : 12.3 µm dirty IR window            → split-window pair with B13
IR_BANDS = [8, 13, 15]

LABEL_PRODUCT = "ABI-L2-RRQPEF"  # Rainfall Rate QPE in mm/hr

# ── Temporal ───────────────────────────────────────────────────────────────────
SEQUENCE_LEN     = 18   # input frames  (3 h at 10-min cadence)
FORECAST_STEPS   = 6    # predict this many steps ahead (1 h)
CADENCE_MIN      = 10   # GOES full-disk scan repeat

# ── Spatial ────────────────────────────────────────────────────────────────────
PATCH_SIZE   = 128   # reduced from 256 for Quadro P2000 (5 GB VRAM)
PATCH_STRIDE = 64    # 50 % overlap during extraction
# ── Patch sampling ─────────────────────────────────────────────────────────────
# Generate candidate patches on a stride grid, then keep a balanced subset.
# This avoids training on thousands of mostly dry/space patches per sequence.
PATCHES_PER_SEQ        = 64
RAINY_PATCHES_PER_SEQ  = 32
HARD_DRY_PATCHES_PER_SEQ = 16  # convective/cold cloud but little or no rain
RANDOM_DRY_PATCHES_PER_SEQ = 16
MIN_VALID_PATCH_FRACTION = 0.50
RAIN_PATCH_MIN_WET_FRACTION = 0.001
CONV_PATCH_MIN_FRACTION = 0.05

# ── Geophysical thresholds ─────────────────────────────────────────────────────
BT_CONV_K   = 240.0  # Band-13 BT below this → deep convective cloud
BT_EXTREME_K = 200.0  # below this → extreme overshooting top
SW_CIRRUS_K = -2.0   # split-window (B15-B13) < this → deep convective, not thin cirrus

# ── DQF ───────────────────────────────────────────────────────────────────────
# ABI L1b DQF encoding:
#   0 = good  |  1 = conditionally usable  |  2 = out-of-range
#   3 = no value  |  4 = focal-plane temperature exceeded
GOOD_DQF      = frozenset({0})      # strict
USABLE_DQF    = frozenset({0, 1})   # relaxed (default for training)

# ── Reproducibility ───────────────────────────────────────────────────────────
# fixes model init, DataLoader shuffle order, and augmentation randomness so
# repeated runs with the same hyperparameters are actually comparable
SEED = 42

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_TYPE    = "convlstm"  # "convlstm" | "vivit"
IN_CHANNELS   = 3           # [B08_BT, B13_BT, B15_BT-B13_BT]
HIDDEN_DIMS   = [64, 128, 256]
KERNEL_SIZE   = 3
BATCH_SIZE    = 1
# rare extreme-rain patches (see RAIN_POS_WEIGHT) can otherwise dominate a
# single BATCH_SIZE=1 step and wipe out prior progress; accumulate gradients
# over several patches (effective batch = BATCH_SIZE * GRAD_ACCUM_STEPS) so
# one outlier patch is averaged against others instead of acting alone
GRAD_ACCUM_STEPS = 4
LR            = 1e-4
NUM_EPOCHS    = 50
GRAD_CLIP     = 1.0
CHECKPOINT_EVERY = 5

# ── Rainfall objective ─────────────────────────────────────────────────────────
RAIN_THRESHOLD_MM     = 1.0
HEAVY_RAIN_MM         = 10.0
LOSS_DETECTION_WEIGHT = 0.75
LOSS_HEAVY_WEIGHT     = 4.0
DETECTION_TEMP_MM     = 0.5
# Pixel-level rain frequency is ~4-5% even inside patches selected as "rainy"
# (patch-level balancing doesn't fix per-pixel imbalance). Weight positive
# (raining) pixels ~(1 - wet_fraction) / wet_fraction so the detection loss
# doesn't just learn to predict "no rain" everywhere.
RAIN_POS_WEIGHT       = 20.0

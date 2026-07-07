"""
01_download_goes.py
Downloads GOES ABI-L1b-RadF (Bands 8, 13, 15) and ABI-L2-RRQPEF from
the NOAA public AWS S3 bucket for a specified date/time range.

Usage
-----
    python 01_download_goes.py --sat GOES-18 --start 2026-05-05T09:00 --end 2026-05-05T12:00
    python 01_download_goes.py --sat GOES-18 --start 2026-05-05T09:00 --end 2026-05-05T12:00 --no_labels

Requirements
------------
    conda install -n vibrio_geoai -c conda-forge s3fs tqdm
"""

import argparse
import re
import ssl
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Workaround for malformed certificates in the Windows trust store that cause
# ssl.SSLContext.load_default_certs() to raise [ASN1: NOT_ENOUGH_DATA].
_orig_load_default_certs = ssl.SSLContext.load_default_certs
def _safe_load_default_certs(self, purpose=ssl.Purpose.SERVER_AUTH):
    try:
        _orig_load_default_certs(self, purpose)
    except ssl.SSLError:
        pass
ssl.SSLContext.load_default_certs = _safe_load_default_certs

import s3fs

sys.path.insert(0, str(Path(__file__).parent))
from config import GOES_BUCKETS, DEFAULT_SAT, IR_BANDS, LABEL_PRODUCT, RAW_DIR


# ── helpers ────────────────────────────────────────────────────────────────────

def date_to_doy(dt):
    return dt.timetuple().tm_yday


def list_hour_files(fs, bucket, product, year, doy, hour):
    prefix = f"{bucket}/{product}/{year}/{doy:03d}/{hour:02d}/"
    try:
        return fs.ls(prefix)
    except FileNotFoundError:
        return []


def filter_band(file_list, band):
    tag = f"C{band:02d}_"
    return [f for f in file_list if tag in Path(f).name]


def nearest_file(file_list, target_dt):
    """Pick the file whose scan-start timestamp is closest to target_dt."""
    # filename pattern: ...sYYYYDDDHHMMSSS...
    pattern = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")

    def file_dt(path):
        m = pattern.search(Path(path).name)
        if not m:
            return None
        y, d, hh, mm, ss = (int(x) for x in m.groups())
        base = datetime(y, 1, 1) + timedelta(days=d - 1,
                                              hours=hh, minutes=mm, seconds=ss)
        return base

    candidates = [(f, file_dt(f)) for f in file_list if file_dt(f) is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda x: abs((x[1] - target_dt).total_seconds()))[0]


def download_file(fs, s3_path, out_dir):
    local = out_dir / Path(s3_path).name
    if local.exists() and local.stat().st_size > 0:
        return local, False   # already cached
    print(f"  ↓  {Path(s3_path).name}")
    fs.get(s3_path, str(local))
    return local, True


# ── main ───────────────────────────────────────────────────────────────────────

def download_range(sat, start_dt, end_dt, download_labels=True):
    bucket  = GOES_BUCKETS[sat]
    fs      = s3fs.S3FileSystem(anon=True)

    current = start_dt
    total_new = 0

    while current <= end_dt:
        year = current.year
        doy  = date_to_doy(current)
        hour = current.hour

        print(f"\n── {sat}  {current.strftime('%Y-%m-%d %H:%M')} UTC ──")

        # ── L1b bands ──────────────────────────────────────────────────────────
        l1b_files = list_hour_files(fs, bucket, "ABI-L1b-RadF", year, doy, hour)

        for band in IR_BANDS:
            band_files = filter_band(l1b_files, band)
            best = nearest_file(band_files, current)
            if best is None:
                print(f"  [Band {band:02d}] no file found")
                continue
            out_dir = RAW_DIR / "L1b"
            out_dir.mkdir(exist_ok=True)
            _, is_new = download_file(fs, best, out_dir)
            if not is_new:
                print(f"  [Band {band:02d}] cached")
            total_new += int(is_new)

        # ── RRQPEF labels ──────────────────────────────────────────────────────
        if download_labels:
            rr_files = list_hour_files(fs, bucket, LABEL_PRODUCT, year, doy, hour)
            best_rr = nearest_file(rr_files, current)
            if best_rr is None:
                print("  [RRQPEF] no file found")
            else:
                out_dir = RAW_DIR / "RRQPEF"
                out_dir.mkdir(exist_ok=True)
                _, is_new = download_file(fs, best_rr, out_dir)
                if not is_new:
                    print("  [RRQPEF] cached")
                total_new += int(is_new)

        current += timedelta(minutes=10)

    print(f"\n── Done. {total_new} new files downloaded to {RAW_DIR} ──")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sat",    default=DEFAULT_SAT, choices=list(GOES_BUCKETS))
    p.add_argument("--start",  required=True, help="e.g. 2026-05-05T09:00")
    p.add_argument("--end",    required=True, help="e.g. 2026-05-05T12:00")
    p.add_argument("--no_labels", action="store_true",
                   help="Skip RRQPEF label download (inference-only mode)")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    start  = datetime.fromisoformat(args.start)
    end    = datetime.fromisoformat(args.end)
    download_range(args.sat, start, end, download_labels=not args.no_labels)

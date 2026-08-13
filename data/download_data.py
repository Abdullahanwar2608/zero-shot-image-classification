"""
data/download_data.py
─────────────────────
Downloads the GBU benchmark data (Xian et al., CVPR 2018) for zero-shot learning.

Datasets supported: AWA2, CUB, SUN
Source: https://datasets.d2.mpi-inf.mpg.de/xian/cvpr18xian.zip

Each dataset provides:
  - res101.mat   : ResNet-101 pre-extracted image features (N × 2048) + labels
  - att_splits.mat : class attribute vectors (K × A) + seen/unseen splits

Usage:
  python -m data.download_data --dataset AWA2 --out data/raw
"""

import os
import sys
import zipfile
import argparse
import hashlib
import requests
from pathlib import Path
from tqdm import tqdm

# ── GBU Benchmark configuration ──────────────────────────────────────────────
GBU_URL = "https://datasets.d2.mpi-inf.mpg.de/xian/cvpr18xian.zip"
GBU_ZIP_NAME = "cvpr18xian.zip"

DATASET_DIRS = {
    "AWA2": "AWA2",
    "CUB":  "CUB",
    "SUN":  "SUN",
    "APY":  "APY",
}

REQUIRED_FILES = {
    "AWA2": ["res101.mat", "att_splits.mat"],
    "CUB":  ["res101.mat", "att_splits.mat"],
    "SUN":  ["res101.mat", "att_splits.mat"],
}


def _sizeof_fmt(num: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if num < 1024.0:
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} TB"


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> Path:
    """Stream-download *url* to *dest* with a tqdm progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: check existing size
    headers = {}
    existing_size = dest.stat().st_size if dest.exists() else 0
    if existing_size:
        headers["Range"] = f"bytes={existing_size}-"

    resp = requests.get(url, headers=headers, stream=True, timeout=60)

    if resp.status_code == 416:          # Range not satisfiable → already complete
        print(f"  [✓] Already downloaded: {dest.name}")
        return dest

    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0)) + existing_size
    mode = "ab" if existing_size else "wb"

    print(f"\n  Downloading {dest.name}  ({_sizeof_fmt(total)})")
    with open(dest, mode) as f, tqdm(
        total=total,
        initial=existing_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=dest.name,
    ) as bar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))

    return dest


def extract_dataset(zip_path: Path, out_dir: Path, dataset: str) -> Path:
    """
    Extract required .mat files for *dataset* from the GBU zip.

    Handles any internal folder structure by searching for the required
    filenames anywhere within the zip.
    """
    required = REQUIRED_FILES.get(dataset, ["res101.mat", "att_splits.mat"])
    dest = out_dir / dataset
    dest.mkdir(parents=True, exist_ok=True)

    print(f"\n  Extracting '{dataset}' from {zip_path.name} ...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()

        # Debug: show a sample of what's in the zip
        print(f"  Zip contains {len(all_names)} entries. Sample paths:")
        for n in all_names[:8]:
            print(f"    {n}")

        extracted = []
        for required_file in required:
            # Find any entry that ends with the required filename
            # and also contains the dataset name somewhere in the path (or not)
            candidates = [
                n for n in all_names
                if n.endswith(required_file) and not n.endswith("/")
            ]
            if not candidates:
                # Try case-insensitive
                candidates = [
                    n for n in all_names
                    if n.lower().endswith(required_file.lower()) and not n.endswith("/")
                ]

            # Prefer entries that contain the dataset name (case-insensitive)
            dataset_candidates = [c for c in candidates if dataset.lower() in c.lower()]
            best = dataset_candidates if dataset_candidates else candidates

            if not best:
                print(f"  [!] Could not find '{required_file}' in zip.")
                continue

            member = best[0]
            target = dest / required_file
            if not target.exists():
                print(f"  Extracting: {member} -> {target.name}")
                with zf.open(member) as src, open(target, "wb") as tgt:
                    tgt.write(src.read())
                extracted.append(required_file)
            else:
                print(f"  [skip] {required_file} already exists.")

        if extracted:
            print(f"  Extracted {len(extracted)} file(s): {extracted}")
        else:
            print(f"  No new files extracted (may already exist).")

    return dest



def check_dataset(data_dir: Path, dataset: str) -> bool:
    """Return True if all required files for *dataset* are present."""
    required = REQUIRED_FILES.get(dataset, [])
    dataset_dir = data_dir / dataset
    return all((dataset_dir / f).exists() for f in required)


def download_dataset(dataset: str, out_dir: str = "data/raw", keep_zip: bool = False) -> Path:
    """
    Full download + extract pipeline for a GBU benchmark dataset.

    Parameters
    ----------
    dataset : str
        One of 'AWA2', 'CUB', 'SUN'.
    out_dir : str
        Directory where the data will be stored.
    keep_zip : bool
        If True, keep the downloaded zip file after extraction.

    Returns
    -------
    Path
        Path to the extracted dataset directory.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset not in REQUIRED_FILES:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {list(REQUIRED_FILES)}")

    # ── Check if already downloaded ──────────────────────────────────────────
    if check_dataset(out_dir, dataset):
        print(f"[✓] Dataset '{dataset}' already present at {out_dir / dataset}")
        return out_dir / dataset

    print(f"\n{'='*60}")
    print(f"  Zero-Shot Learning — GBU Benchmark Download")
    print(f"  Dataset  : {dataset}")
    print(f"  Dest dir : {out_dir.resolve()}")
    print(f"{'='*60}")

    # ── Download zip ─────────────────────────────────────────────────────────
    zip_path = out_dir / GBU_ZIP_NAME
    try:
        download_file(GBU_URL, zip_path)
    except requests.exceptions.RequestException as e:
        print(f"\n[✗] Download failed: {e}")
        print("\nPlease download manually from:")
        print(f"  {GBU_URL}")
        print(f"And place the '{dataset}/' folder (with res101.mat & att_splits.mat)")
        print(f"inside: {(out_dir / dataset).resolve()}")
        sys.exit(1)

    # ── Extract ───────────────────────────────────────────────────────────────
    dataset_path = extract_dataset(zip_path, out_dir, dataset)

    # ── Cleanup zip (optional) ────────────────────────────────────────────────
    if not keep_zip and zip_path.exists():
        zip_path.unlink()
        print(f"  Removed zip: {zip_path.name}")

    # ── Verify ────────────────────────────────────────────────────────────────
    if not check_dataset(out_dir, dataset):
        missing = [
            f for f in REQUIRED_FILES[dataset]
            if not (out_dir / dataset / f).exists()
        ]
        raise FileNotFoundError(
            f"Download succeeded but required files missing: {missing}\n"
            f"Expected in: {out_dir / dataset}"
        )

    print(f"\n[✓] Dataset '{dataset}' ready at: {dataset_path.resolve()}")
    return dataset_path


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download GBU benchmark datasets for ZSL.")
    parser.add_argument("--dataset", type=str, default="AWA2",
                        choices=list(REQUIRED_FILES), help="Dataset to download")
    parser.add_argument("--out", type=str, default="data/raw",
                        help="Output directory for raw data")
    parser.add_argument("--keep-zip", action="store_true",
                        help="Keep the downloaded zip file after extraction")
    args = parser.parse_args()

    download_dataset(args.dataset, args.out, keep_zip=args.keep_zip)

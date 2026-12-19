"""Dataset acquisition, cleaning and normalization.

Ported from the original Colab notebook's exploration/cleaning cells:
  * raw download via kagglehub (optional — a local CSV works too),
  * leakage-safe cleaning (nulls / blanks / "empty" / duplicates / conflicts),
  * construction of `final_normalized_df` (body stripped of behavioural signals).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from . import config, features


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------
def download_dataset(force_download: bool = False) -> Path:
    """Download the Kaggle dataset with kagglehub (requires `kagglehub`).

    Returns the directory that contains `Phishing_Email.csv`.
    Honours `PHISHING_RAW_CSV` if you already have the file locally.
    """
    override = config.raw_csv_path()
    if override is not None and not force_download:
        print(f"Using local dataset: {override}")
        return override.parent

    try:
        import kagglehub  # lazy import: optional dependency
    except ImportError as exc:
        raise ImportError(
            "kagglehub is not installed. Run `pip install kagglehub`, or place "
            f"{config.RAW_CSV_NAME} in {config.data_dir()}/ (or set PHISHING_RAW_CSV)."
        ) from exc

    dataset_dir = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    print(f"Dataset downloaded to: {dataset_dir}")
    return dataset_dir


def resolve_raw_csv() -> Path:
    """Locate the raw CSV: env override -> data/<name> -> kagglehub download."""
    override = config.raw_csv_path()
    if override is not None:
        return override

    local = config.data_dir() / config.RAW_CSV_NAME
    if local.exists():
        return local

    dataset_dir = download_dataset()
    candidate = dataset_dir / config.RAW_CSV_NAME
    if candidate.exists():
        return candidate
    # fall back: search inside a versioned sub-directory
    hits = list(dataset_dir.rglob(config.RAW_CSV_NAME))
    if hits:
        return hits[0]
    raise FileNotFoundError(
        f"{config.RAW_CSV_NAME} not found under {dataset_dir}. "
        f"Place it manually in {config.data_dir()}/."
    )


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Read the raw Phishing_Email.csv."""
    csv_path = Path(path) if path is not None else resolve_raw_csv()
    print(f"Reading raw data from: {csv_path}")
    return pd.read_csv(csv_path)


# ---------------------------------------------------------------------------
# Cleaning (data-leakage removal)
# ---------------------------------------------------------------------------
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the notebook's cleaning report and return `df_clean`."""
    initial_rows = len(df)

    text_str = df["Email Text"].astype(str)
    is_valid_text = (
        df["Email Text"].notna()
        & (text_str.str.strip() != "")
        & (text_str.str.strip().str.lower() != "empty")
    )
    df_clean = df.loc[is_valid_text].copy()
    after_empty_filter = len(df_clean)

    df_clean = df_clean.drop_duplicates(subset=["Email Text", "Email Type"], keep="first")
    after_exact_dedup = len(df_clean)

    label_counts_per_text = df_clean.groupby("Email Text")["Email Type"].transform("nunique")
    conflicting_rows = int((label_counts_per_text > 1).sum())
    df_clean = df_clean.loc[label_counts_per_text == 1].copy()

    df_clean = df_clean.drop(columns=["Unnamed: 0"], errors="ignore").reset_index(drop=True)

    print("=== BÁO CÁO LÀM SẠCH DỮ LIỆU ===")
    print(f"Số dòng ban đầu:                      {initial_rows:,}")
    print(
        f"Sau bước 1 (lọc null/rỗng/'empty'):   {after_empty_filter:,} "
        f"(đã xóa {initial_rows - after_empty_filter:,} dòng)"
    )
    print(
        f"Sau bước 2 (xóa trùng lặp hoàn toàn): {after_exact_dedup:,} "
        f"(đã xóa {after_empty_filter - after_exact_dedup:,} dòng)"
    )
    print(
        f"Sau bước 3 (xóa nhãn mâu thuẫn):      {len(df_clean):,} "
        f"(đã xóa {conflicting_rows:,} dòng)"
    )
    total_removed = initial_rows - len(df_clean)
    print(
        f"-> Tổng cộng đã loại bỏ:              {total_removed:,} dòng "
        f"({total_removed / initial_rows * 100:.2f}%)"
    )

    print("\n=== THÔNG TIN DỮ LIỆU SẠCH (df_clean) ===")
    print(f"Shape:   {df_clean.shape}")
    print(f"Columns: {df_clean.columns.tolist()}")
    print(f"Số ô null còn lại:\n{df_clean.isnull().sum()}")

    print("\n=== PHÂN BỐ NHÃN SAU KHI LÀM SẠCH ===")
    summary = pd.DataFrame(
        {
            "Số lượng": df_clean["Email Type"].value_counts(),
            "Tỷ lệ (%)": (df_clean["Email Type"].value_counts(normalize=True) * 100).round(2),
        }
    )
    print(summary)

    counts = df_clean["Email Type"].value_counts()
    if len(counts) == 2:
        ir = counts.max() / counts.min()
        print(f"\nTỷ lệ mất cân bằng (IR): {ir:.2f} : 1")

    return df_clean


# ---------------------------------------------------------------------------
# Normalization (feature-table construction)
# ---------------------------------------------------------------------------
def build_normalized(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Strip behavioural signals from the body and attach the 5 count columns."""
    normalized_features_df = features.strip_and_count_features(df_clean["Email Text"])
    final_normalized_df = pd.concat(
        [df_clean[["Email Type"]], normalized_features_df], axis=1
    )
    return final_normalized_df


def prepare(save: bool = True, raw_path: Path | str | None = None) -> pd.DataFrame:
    """Full pipeline: raw CSV -> clean -> normalize -> (optionally) save CSV."""
    df = load_raw(raw_path)
    df_clean = clean_dataset(df)
    final_normalized_df = build_normalized(df_clean)

    if save:
        config.ensure_dirs()
        out = config.normalized_csv_path()
        final_normalized_df.to_csv(out, index=False, encoding="utf-8")
        size_mb = out.stat().st_size / (1024 * 1024)
        print(f"\nĐã lưu thành công tại: {out}")
        print(
            f"Kích thước bảng: {final_normalized_df.shape} | "
            f"Dung lượng file: {size_mb:.2f} MB"
        )
    return final_normalized_df


def load_normalized(required: bool = True) -> pd.DataFrame | None:
    """Load final_normalized_df.csv from the data directory (if present)."""
    path = config.normalized_csv_path()
    if path.exists():
        return pd.read_csv(path)
    if required:
        raise FileNotFoundError(
            f"{path} not found — run `phishing-detector prepare` first."
        )
    return None

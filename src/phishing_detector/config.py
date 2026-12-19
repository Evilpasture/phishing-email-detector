"""Central configuration for the phishing-email-detector repository.

All paths are resolved relative to the current working directory (or an
environment-variable override), so the project runs identically on a laptop,
a university server, a Docker container, or inside Google Colab — without
`google.colab`, `drive.mount()`, or any hardcoded `/content/...` path.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment-overridable roots
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("PHISHING_DATA_DIR", "data")).expanduser()
ARTIFACTS_DIR = Path(os.environ.get("PHISHING_ARTIFACTS_DIR", "artifacts")).expanduser()

# Raw Kaggle dataset --------------------------------------------------------
KAGGLE_DATASET = "subhajournal/phishingemails"
RAW_CSV_NAME = "Phishing_Email.csv"

# Derived artefacts ---------------------------------------------------------
NORMALIZED_CSV_NAME = "final_normalized_df.csv"
FEATURES_PREVIEW_CSV_NAME = "phishing_email_features_preview.csv"
EMBEDDINGS_SUBDIR = "Phishing_Embeddings"
EMBEDDINGS_CSV_NAME = "bge_512_mean_max_embeddings.csv"

# Serialized model bundles --------------------------------------------------
MODEL_BUNDLE_NAME = "phishing_lr_tfidf_meta_pipeline.joblib"
LEGACY_MODEL_BUNDLE_NAME = "phishing_nb_binary_meta_pipeline.joblib"

# Embedding model defaults --------------------------------------------------
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Locked experimental protocol (must stay fixed for reproducibility) --------
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_FOLDS = 5
N_INNER_FOLDS = 3


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
def data_dir() -> Path:
    """Directory holding raw + derived datasets (env: PHISHING_DATA_DIR)."""
    return DATA_DIR


def artifacts_dir() -> Path:
    """Directory holding models, embeddings and reports (env: PHISHING_ARTIFACTS_DIR)."""
    return ARTIFACTS_DIR


def raw_csv_path() -> Path | None:
    """Explicit raw CSV override (env: PHISHING_RAW_CSV), else data/<name>."""
    override = os.environ.get("PHISHING_RAW_CSV")
    if override:
        return Path(override).expanduser()
    candidate = data_dir() / RAW_CSV_NAME
    return candidate if candidate.exists() else None


def normalized_csv_path() -> Path:
    return data_dir() / NORMALIZED_CSV_NAME


def features_preview_csv_path() -> Path:
    return data_dir() / FEATURES_PREVIEW_CSV_NAME


def embeddings_csv_path() -> Path:
    return data_dir() / EMBEDDINGS_SUBDIR / EMBEDDINGS_CSV_NAME


def model_bundle_path() -> Path:
    """Primary model bundle (env: PHISHING_MODEL_PATH overrides)."""
    override = os.environ.get("PHISHING_MODEL_PATH")
    if override:
        return Path(override).expanduser()
    return artifacts_dir() / MODEL_BUNDLE_NAME


def legacy_model_bundle_path() -> Path:
    return artifacts_dir() / LEGACY_MODEL_BUNDLE_NAME


def ensure_dirs() -> None:
    """Create the data/artifact trees if they do not exist yet."""
    data_dir().mkdir(parents=True, exist_ok=True)
    (data_dir() / EMBEDDINGS_SUBDIR).mkdir(parents=True, exist_ok=True)
    artifacts_dir().mkdir(parents=True, exist_ok=True)

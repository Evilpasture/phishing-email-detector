# Phishing Email Detector — portable repository

A **Google-Colab-free** rebuild of the `HM.ipynb` research notebook. The
original notebook was virtually non-portable: it hard-wired `drive.mount()`,
`/content/drive/MyDrive/...` paths, `!pip install` cells, `google.colab` APIs
and Colab's global-variable execution model. This repository keeps the
**exact experimental protocol** (locked splits, seeds, grids, metrics) while
running anywhere: laptop, server, Docker, VS Code, plain Jupyter — or Colab,
since nothing here requires it.

## Repository layout

```
phishing-email-detector/
├── pyproject.toml              # package metadata + all dependencies (uv sync)
├── src/phishing_detector/
│   ├── config.py               # ALL paths via env vars — no /content, no Drive
│   ├── data.py                 # download → clean → normalize (leakage-safe)
│   ├── features.py             # 5 behavioural regex features (single source of truth)
│   ├── embeddings.py           # optional BGE-512 chunked embedding stage
│   ├── train.py                # locked 80/20 split, 5-Fold CV (2 branches), final fit
│   ├── evaluate.py             # test metrics, fit check, ROC/PR, error analysis, near-duplicate audit
│   ├── pipeline.py             # joblib bundle save/load + predict_email()
│   ├── app.py                  # Gradio UI (replaces the Colab demo cell)
│   └── cli.py                  # phishing-detector download|prepare|embed|train|serve|predict
├── notebooks/
│   ├── 01_phishing_analysis.ipynb   # the rebuilt, fully portable notebook
│   └── archive/HM_colab_original.ipynb  # untouched original (provenance)
├── data/                       # datasets (git-ignored; see data/README.md)
└── artifacts/                  # models, CV tables, figures (git-ignored)
```

## Quick start

Needs Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Evilpasture/phishing-email-detector
cd phishing-email-detector
uv sync                           # env + every dependency

# 1) Data: pick ONE of the two options
#    a. ready-made CSVs and embeddings from the shared Drive folder
uvx gdown --folder https://drive.google.com/drive/folders/1FpCvL3ZQTDRqhLOkeDD9dhDXts5gLK2b -O data
#    b. rebuild from Kaggle
uv run phishing-detector download
uv run phishing-detector prepare     # clean + features -> data/final_normalized_df.csv
uv run phishing-detector embed       # optional BGE-512 stage (GPU recommended)

# 2) Train (CV on both branches -> final model -> test evaluation -> bundle)
uv run phishing-detector train

# 3) Use it
uv run phishing-detector predict --text "URGENT! You won $5,000. Click http://claim-prize-now.com"
uv run phishing-detector serve    # Gradio UI at http://localhost:7860
```

`train` overwrites the two model files tracked in `artifacts/`. Run
`git restore artifacts` afterwards if you want to keep the committed ones.

If the embeddings file is missing, `train` automatically runs **without** the
BGE-512 feature rows (Binary / TF-IDF branches only) and says so.

## Notebook

```bash
uv run --with jupyter jupyter lab notebooks/01_phishing_analysis.ipynb
```

`notebooks/01_phishing_analysis.ipynb` mirrors the original cell-by-cell
(EDA → cleaning → features → embeddings → CV → final training → evaluation →
serialization → UI) but:

* imports everything from the `phishing_detector` package instead of
  re-defining code in cells,
* reads/writes only repo-relative paths (`data/`, `artifacts/`),
* has no `!pip`, no `drive.mount`, no `google.colab`, no `/content`.

The current Colab notebook is kept at `notebooks/archive/HM_colab_original.ipynb`;
[`notebooks/archive/README.md`](notebooks/archive/README.md) explains how to run it in Colab.
After exporting a new version to that path, rebuild the portable notebook with
`uv run --with nbformat python scripts/build_notebook.py`.

## What was decoupled

| Colab dependency (original) | Replacement (this repo) |
| :--- | :--- |
| `from google.colab import drive` + `drive.mount('/content/drive')` | `config.py` — `data/` & `artifacts/` dirs (env: `PHISHING_DATA_DIR`, `PHISHING_ARTIFACTS_DIR`) |
| `/content/drive/MyDrive/du_lieu_hoc_may/...` (14 cells) | Path helpers: `config.normalized_csv_path()`, `config.model_bundle_path()`, … |
| `!pip install -q …` cells | declared once in `pyproject.toml`, installed by `uv sync` |
| kagglehub `/root/.cache/...` fallback path | `data.py:resolve_raw_csv()` — env override → `data/` → lazy kagglehub download |
| `phishing_detector.py` written *from* a notebook cell | real module: `src/phishing_detector/pipeline.py` |
| Gradio cell with `drive.mount` + `share=True` | `phishing-detector serve` (share via `--share` / `PHISHING_GRADIO_SHARE=1`) |
| Notebook globals (`df_clean`, `X_embeddings`, …) shared between cells | Explicit function signatures in `train.py` / `evaluate.py` |
| `display(...)` inside library code | plain `print`; plotting returned as matplotlib objects |

## Reproducibility

The experimental protocol is frozen in `config.py` and must not change if you
want numbers comparable with the original report:

* stratified 80/20 split, `random_state=42`,
* outer 5-fold CV + inner 3-fold hyper-parameter search, `shuffle=True, random_state=42`,
* grids: `C ∈ {0.5, 1, 2, 5}`, `alpha ∈ {0.001, 0.01, 0.1, 0.5, 1.0} × fit_prior ∈ {T, F}`,
* TF-IDF / Binary `max_features=5000`, meta features `log1p + MinMaxScaler` fit **per fold**.

Reference results from the original run (20% held-out test):

| Phương án | F1 CV (Mean ± Std) | F1 Test | ROC-AUC Test | Vai trò |
| :--- | :---: | :---: | :---: | :--- |
| PA1 Baseline (always Phishing) | 0.5443 ± 0.0001 | 0.5442 | 0.5000 | Mô hình mốc |
| **PA2 Logistic Regression (TF-IDF + 5 Meta)** | **0.9713 ± 0.0063** | **0.9770** | **0.9982** | **Mô hình chốt** |
| PA3 Multinomial NB (Binary + 5 Meta) | 0.9586 ± 0.0054 | 0.9617 | 0.9938 | Đối chiếu báo cáo |

## License

MIT (see `pyproject.toml`). Dataset: Kaggle *Phishing Emails*
(`subhajournal/phishingemails`) — check the dataset's own license before
redistributing.

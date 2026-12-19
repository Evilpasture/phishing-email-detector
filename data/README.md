# `data/` — datasets (not tracked by git)

All CSVs live here by default. Override with `PHISHING_DATA_DIR` (or
`PHISHING_RAW_CSV` for the raw file specifically).

## Expected files

| File | Origin | Size | Required by |
| :--- | :--- | ---: | :--- |
| `Phishing_Email.csv` | Kaggle: `subhajournal/phishingemails` | ~30 MB | `phishing-detector prepare` |
| `final_normalized_df.csv` | **generated** by `phishing-detector prepare` | ~47 MB | `phishing-detector train` |
| `Phishing_Embeddings/bge_512_mean_max_embeddings.csv` | **generated** by `phishing-detector embed` (or copied from the shared Drive folder) | — | optional — enables the BGE-512 CV branch |

## Getting the data

**Option A — from the shared Google Drive folder**
<https://drive.google.com/drive/folders/1FpCvL3ZQTDRqhLOkeDD9dhDXts5gLK2b>

Download these into `data/` (and the embeddings sub-folder):

- `final_normalized_df.csv` → `data/final_normalized_df.csv`
- `Phishing_Embeddings/` → `data/Phishing_Embeddings/`
- `phishing_lr_tfidf_meta_pipeline.joblib`,
  `phishing_nb_binary_meta_pipeline.joblib` → `artifacts/`
  (skip these if you prefer to retrain from scratch)

**Option B — regenerate everything yourself**

```bash
pip install -e ".[data]"
phishing-detector download      # fetches Phishing_Email.csv from Kaggle
phishing-detector prepare       # cleans + builds final_normalized_df.csv
pip install -e ".[embed]"
phishing-detector embed         # builds the BGE-512 embeddings CSV
```

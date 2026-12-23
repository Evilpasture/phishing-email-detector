# `HM_colab_original.ipynb` — running the Colab notebook

This is the research notebook as exported from Google Colab, outputs included.
For a run outside Colab, use [`../01_phishing_analysis.ipynb`](../01_phishing_analysis.ipynb)
and the [root README](../../README.md).

## 1. Python environment

| Item | Value |
| :--- | :--- |
| Platform | Google Colab, Python 3 |
| Hardware | T4 GPU is selected in the notebook metadata. Only the embedding cell benefits from it. |
| Local execution | Not supported as-is (uses `google.colab`, `/content/...`, `/kaggle/input/...`) |

Set the hardware under **Runtime → Change runtime type**. Colab updates its
libraries over time. To keep them stable, pick a *Runtime version* in the same
dialog; Colab keeps past versions for one year
([Colab runtime version FAQ](https://research.google.com/colaboratory/runtime-version-faq.html)).

## 2. Dependencies

Colab preinstalls `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`,
`seaborn`, `torch`, `tqdm`, `joblib` and `kagglehub`. The notebook installs the
rest in its own cells:

```python
!pip install -q sentence-transformers transformers   # embedding section
!pip install -q gdown                                # data download
!pip install -q gradio gdown                         # UI
```

The model files in the shared Drive folder were pickled with
**scikit-learn 1.6.1**. Other versions warn (`InconsistentVersionWarning`) and
are not guaranteed to load them correctly. If that matters, run
`%pip install scikit-learn==1.6.1` first and restart the session.

## 3. Data setup

| File | What it is | Approx. size |
| :--- | :--- | ---: |
| `Phishing_Email.csv` | Raw data, [Kaggle `subhajournal/phishingemails`](https://www.kaggle.com/datasets/subhajournal/phishingemails) | 18,650 rows |
| `final_normalized_df.csv` | Cleaned text + 5 count features (17,535 rows) | 50 MB |
| `Phishing_Embeddings/bge_512_mean_max_embeddings.csv` | BGE embeddings (768 columns + `target`) | 166 MB |
| `phishing_detector.py` | Inference module used by the UI cell | 2 KB |
| `phishing_lr_tfidf_meta_pipeline.joblib` | Saved final model | 220 KB |

The raw data is downloaded by the `kagglehub` cells (public dataset). The other
files are in the
[shared Drive folder](https://drive.google.com/drive/folders/1FpCvL3ZQTDRqhLOkeDD9dhDXts5gLK2b),
which the `gdown` cell downloads into `phishing-email-detector/data/`. You do not
need to clone the repository for that; the cell creates the folders.

`.joblib` files can execute code when loaded. Only load files you trust.

## 4. Run order

Run from top to bottom, with these points in mind:

1. **Drive mount.** The "save CSV" cell calls `drive.mount()` and writes to
   `MyDrive/du_lieu_hoc_may/`. Authorize it when asked.
2. **Skip the embedding cell** (under *Nhúng văn bản*) unless you want to
   rebuild the embeddings. It looks for the file in *your* Drive, so on a new
   account it recomputes everything, even though the `gdown` cell just below
   downloads a ready-made copy. If you use *Run all*, expect this extra time.
3. **Before the UI cell**, copy the model into your Drive. If you ran the Drive
   mount above, the UI module looks for the model there, and this notebook no
   longer has a cell that saves it:

   ```python
   !cp phishing-email-detector/data/phishing_lr_tfidf_meta_pipeline.joblib /content/drive/MyDrive/du_lieu_hoc_may/
   ```
4. The UI cell launches Gradio with `share=True`. Anyone with the link can use
   the app while the session is running.

## 5. Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `/kaggle/input/phishingemails/Phishing_Email.csv` not found | Replace that `DATA_PATH` with `os.path.join(path, "Phishing_Email.csv")`, where `path` comes from the first `kagglehub` cell. |
| `final_normalized_df.csv` or embeddings not found | Run the `gdown` cell. It skips the download when both files already exist. |
| `gdown` fails (quota or permission) | Download the files from the Drive link in a browser and upload them to the paths above. |
| `FileNotFoundError` for the `.joblib` in the UI cell | Do step 3 above, then rerun the cell. |
| `NameError` part-way through | The session restarted. Use **Runtime → Run before**, then continue. |

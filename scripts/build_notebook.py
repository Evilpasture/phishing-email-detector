"""Rebuild the Colab notebook as a portable notebook inside the repository.

Run from the repository root:  python scripts/build_notebook.py

The original notebook is archived untouched; this script produces
notebooks/01_phishing_analysis.ipynb with every Colab dependency replaced by
an import from the phishing_detector package (same order, same analysis).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = REPO_ROOT / "notebooks" / "archive" / "HM_colab_original.ipynb"
OUTPUT = REPO_ROOT / "notebooks" / "01_phishing_analysis.ipynb"

# Source of truth: the archived original inside the repo (fallback: raw upload).
for _candidate in (ARCHIVE, Path("/home/user/uploads/HM.ipynb.txt")):
    if _candidate.exists():
        ORIGINAL = _candidate
        break
else:
    raise SystemExit("Original notebook not found (expected in notebooks/archive/).")


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip("\n"))


def code(source: str):
    return nbf.v4.new_code_cell(source.strip("\n"))


def build() -> None:
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))

    # Look cells up by their Colab cell id, so that inserting or moving cells in
    # Colab does not silently pull the wrong text into the rebuilt notebook.
    by_id = {c["metadata"].get("id"): c for c in original["cells"]}

    def orig_md(cell_id: str) -> str:
        cell = by_id[cell_id]
        assert cell["cell_type"] == "markdown", cell_id
        return "".join(cell["source"])

    # ------------------------------------------------------------------ intro
    cells = [
        md(
            """
# Phishing Email Detector — Notebook di động (không phụ thuộc Google Colab)

Notebook này là bản **xây dựng lại từ notebook Colab gốc** để chạy được ở mọi
nơi: máy cá nhân, server, Docker, VS Code, Jupyter thường — hoặc Colab, vì
không có gì ở đây *cần* Colab. Toàn bộ logic nằm trong package
`phishing_detector`; notebook chỉ điều phối và trực quan hóa.

**Chuẩn bị (một lần):**
```bash
uv sync                        # từ thư mục gốc của repository
# Đặt dữ liệu vào data/  (xem data/README.md):
#   data/final_normalized_df.csv  +  data/Phishing_Embeddings/*.csv
```

**Các thay đổi so với bản gốc:** không `drive.mount()`, không đường dẫn
`/content/...`, không `!pip install`, không `google.colab`; mọi đường dẫn đi
qua `phishing_detector.config` (đổi bằng env `PHISHING_DATA_DIR`,
`PHISHING_ARTIFACTS_DIR`).
"""
        ),
        md(orig_md("JJKwU3NSOuTo")),  # mốc dự báo / loại bỏ rò rỉ / thước đo
        md(
            """
## 2. Nguồn dữ liệu

Kaggle *Phishing Emails*: https://www.kaggle.com/datasets/subhajournal/phishingemails

Đơn vị quan sát: mỗi dòng là một email (`Email Text`) kèm nhãn `Email Type`
(`Safe Email` / `Phishing Email`). Bản thô có 18,650 dòng; sau khi làm sạch còn 17,535 dòng.
"""
        ),
        md(orig_md("7aZXJqm8Xx15")),  # KHÁM PHÁ DỮ LIỆU
        # ----------------------------------------------------------- setup
        code(
            """
# Cài đặt package nếu chạy từ notebook (bỏ qua nếu đã cài sẵn)
import importlib.util, os, subprocess, sys
from pathlib import Path

# Jupyter khởi động trong notebooks/; chuyển về gốc repo để data/ và artifacts/ đúng chỗ
ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists()), None)
if ROOT is not None:
    os.chdir(ROOT)
if importlib.util.find_spec("phishing_detector") is None:
    subprocess.check_call(["uv", "sync"])

from phishing_detector import config, data, features, train, evaluate, pipeline

config.ensure_dirs()
print("DATA_DIR      :", config.data_dir().resolve())
print("ARTIFACTS_DIR :", config.artifacts_dir().resolve())
print("Raw CSV       :", config.raw_csv_path() or "(chưa có — sẽ thử kagglehub)")
print("Normalized CSV:", config.normalized_csv_path())
print("Embeddings    :", config.embeddings_csv_path())
print("Model bundle  :", config.model_bundle_path())
"""
        ),
        # ------------------------------------------------------------- EDA
        code(
            """
# Nạp dữ liệu thô (ưu tiên data/Phishing_Email.csv, env PHISHING_RAW_CSV, hoặc Kaggle)
import pandas as pd

df = data.load_raw()

# 1. Shape, columns, dtypes
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\\nDtypes:\\n", df.dtypes)

# 2. Class distribution
print("\\nClass counts:\\n", df["Email Type"].value_counts(dropna=False))
print("\\nClass proportions:\\n", df["Email Type"].value_counts(normalize=True, dropna=False))

# 3. Missing, blank, duplicate checks
text_clean = df["Email Text"].fillna("")
is_blank = text_clean.str.strip() == ""

print("\\nNull counts:\\n", df.isnull().sum())
print("Blank/whitespace Email Text rows:", int(is_blank.sum()))
print("Duplicate Email Text (extra rows):", int(df["Email Text"].duplicated().sum()))
print(
    "Duplicate (Email Text, Email Type) (extra rows):",
    int(df.duplicated(subset=["Email Text", "Email Type"]).sum()),
)

# Texts appearing under more than one Email Type
conflicting_texts = (
    df.dropna(subset=["Email Text"]).groupby("Email Text")["Email Type"].nunique()
)
conflict_list = conflicting_texts[conflicting_texts > 1].index
print("Texts with conflicting labels:", len(conflict_list))
if len(conflict_list) > 0:
    display(df[df["Email Text"].isin(conflict_list)][["Unnamed: 0", "Email Type", "Email Text"]].head(5))

# 4. Unnamed: 0 check
s = df["Unnamed: 0"]
print(
    f"\\nUnnamed: 0 -> min={s.min()}, max={s.max()}, "
    f"nunique={s.nunique()}, exact_0_to_N-1={(s.values == range(len(df))).all()}"
)

# 5. Text length distribution & largest outliers
lengths = pd.DataFrame({
    "char_len": text_clean.str.len(),
    "word_count": text_clean.str.split().str.len(),
})
print("\\nLength quantiles:\\n", lengths.quantile([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]))

print("\\nTop 5 longest emails by character count:")
top_long = df.assign(char_len=lengths["char_len"], word_count=lengths["word_count"]).nlargest(5, "char_len")
display(top_long[["Unnamed: 0", "Email Type", "char_len", "word_count"]])
"""
        ),
        # --------------------------------------------------------- cleaning
        code(
            """
# Làm sạch dữ liệu & loại bỏ rò rỉ (null / rỗng / "empty" / trùng lặp / nhãn mâu thuẫn)
df_clean = data.clean_dataset(df)
"""
        ),
        # -------------------------------------------------- feature preview
        code(
            """
# Bảng xem trước đặc trưng thô (giữ nguyên như notebook gốc)
preview_df = pd.concat(
    [df_clean[["Email Text", "Email Type"]], features.extract_features(df_clean["Email Text"])],
    axis=1,
)
preview_path = config.features_preview_csv_path()
preview_df.to_csv(preview_path, index=False)
print(f"Features CSV preview saved to: {preview_path}")

pd.set_option("display.max_columns", None)
display(preview_df.head(10))
"""
        ),
        # -------------------------------------------------- normalization
        code(
            """
# Tách 5 đặc trưng hành vi & xóa chúng khỏi thân văn bản (tránh đếm trùng)
final_normalized_df = data.build_normalized(df_clean)
display(final_normalized_df.head(10))
"""
        ),
        # ----------------------------------------------- save (was Drive cell)
        code(
            """
# Lưu final_normalized_df.csv vào data/ (thay cho drive.mount() ở bản gốc)
save_path = config.normalized_csv_path()
final_normalized_df.to_csv(save_path, index=False, encoding="utf-8")
file_size_mb = save_path.stat().st_size / (1024 * 1024)
print(f"Đã lưu thành công tại: {save_path}")
print(
    f"Kích thước bảng: {final_normalized_df.shape} | "
    f"Dung lượng file: {file_size_mb:.2f} MB"
)
"""
        ),
        code(
            """
# Thống kê mô tả 5 cột đếm trước
print("=== Summary Statistics of Pre-Counted Features ===")
display(final_normalized_df[features.META_COLS].describe())

print("\\n=== Number of Emails Containing At Least One of the Target Features ===")
for col in features.META_COLS:
    non_zero_count = (final_normalized_df[col] > 0).sum()
    percentage = (non_zero_count / len(final_normalized_df)) * 100
    print(f"{col}: {non_zero_count} emails ({percentage:.2f}%)")

if (final_normalized_df["file_count"] > 0).any():
    print("\\n=== Sample Emails containing File Extensions ===")
    display(
        final_normalized_df[final_normalized_df["file_count"] > 0]
        [["Email Type", "stripped_text_body", "file_count"]].head(3)
    )

if (final_normalized_df["html_count"] > 0).any():
    print("\\n=== Sample Emails containing HTML structures ===")
    display(
        final_normalized_df[final_normalized_df["html_count"] > 0]
        [["Email Type", "stripped_text_body", "html_count"]].head(3)
    )
"""
        ),
        # ------------------------------------------------------------- EDA
        md(orig_md("I6xFFXuouO_8")),
        code(
            """
# Biểu đồ so sánh đặc trưng (đọc từ data/ thay vì Drive)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df_eda = final_normalized_df.copy() if "final_normalized_df" in globals() else data.load_normalized()
df_eda["stripped_text_body"] = df_eda["stripped_text_body"].fillna("").astype(str)
df_eda["word_count"] = df_eda["stripped_text_body"].apply(lambda s: len(s.split()))
df_eda["log10_words"] = np.log10(df_eda["word_count"] + 1)

meta_cols = features.META_COLS
label_order = ["Safe Email", "Phishing Email"]
palette = ["#4C72B0", "#DD8452"]

rate_rows = []
for col in meta_cols:
    for lbl in label_order:
        sub = df_eda[df_eda["Email Type"] == lbl]
        rate_rows.append({
            "Đặc trưng": col.replace("_count", ""),
            "Loại Email": lbl,
            "Tỷ lệ (%)": (sub[col] > 0).mean() * 100,
        })
df_rates = pd.DataFrame(rate_rows)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

sns.barplot(
    data=df_rates, x="Đặc trưng", y="Tỷ lệ (%)",
    hue="Loại Email", hue_order=label_order, palette=palette, ax=axes[0],
)
axes[0].set_title("A. Tỷ lệ email chứa các tín hiệu cấu trúc theo lớp", fontsize=11.5, fontweight="bold")
axes[0].set_xlabel("Đặc trưng hành vi / cấu trúc")
axes[0].set_ylabel("Tỷ lệ email có tín hiệu (%)")
axes[0].set_ylim(0, df_rates["Tỷ lệ (%)"].max() * 1.18)
for container in axes[0].containers:
    axes[0].bar_label(container, fmt="%.1f%%", fontsize=8.5, padding=2)

sns.boxplot(
    data=df_eda, x="Email Type", y="log10_words",
    order=label_order, palette=palette, width=0.42, ax=axes[1],
)
axes[1].set_title("B. Phân phối độ dài nội dung email (thang log10)", fontsize=11.5, fontweight="bold")
axes[1].set_xlabel("")
axes[1].set_ylabel("log10(Số từ + 1)")

plt.tight_layout()
plt.show()

med_words = df_eda.groupby("Email Type")["word_count"].median().round(0).astype(int)
print("=== BẢNG TỶ LỆ XUẤT HIỆN ĐẶC TRƯNG (%) ===")
print(df_rates.pivot(index="Đặc trưng", columns="Loại Email", values="Tỷ lệ (%)").round(2))
print(
    f"\\nTrung vị số từ — Safe Email: {med_words['Safe Email']} từ | "
    f"Phishing Email: {med_words['Phishing Email']} từ"
)
"""
        ),
        md(orig_md("lTSgcxuswunk")),
        # ------------------------------------------------------- embeddings
        md(orig_md("JFRv8j6JJo1T")),
        code(
            """
# Nhúng văn bản với BGE-512 (tùy chọn).
# Cài đặt trước:  uv sync   (phụ thuộc đã có từ pyproject)
# Bỏ qua hoàn toàn nếu data/Phishing_Embeddings/*.csv đã có sẵn.
from phishing_detector import embeddings

try:
    X_embeddings, y_emb = embeddings.load_embeddings(n_rows=len(final_normalized_df))
    import numpy as np
    assert np.array_equal((final_normalized_df["Email Type"] == "Phishing Email").astype(int).values, y_emb), \\
        "Thứ tự dòng giữa bảng đặc trưng và file nhúng không khớp!"
except FileNotFoundError as exc:
    print("[info]", exc)
    print("[info] Chạy tiếp KHÔNG có nhúng BGE (chỉ Binary / TF-IDF).")
    X_embeddings = None
"""
        ),
        # ------------------------------------------- load/save files (Drive)
        md("#Mở file đã lưu trong `data/` (thay cho Google Drive)"),
        md(orig_md("_ymcaOceByM4")),
        code(
            """
# Khôi phục/lưu final_normalized_df.csv trong data/ (thay cho drive.mount)
import os

if "final_normalized_df" not in globals():
    print("Không tìm thấy biến 'final_normalized_df' trong RAM.")
    final_normalized_df = data.load_normalized()   # nạp lại từ data/
    print("Đã nạp lại từ:", config.normalized_csv_path())

save_path = config.normalized_csv_path()
final_normalized_df.to_csv(save_path, index=False, encoding="utf-8")
file_size_mb = save_path.stat().st_size / (1024 * 1024)
print(f"Đã lưu thành công tại: {save_path}")
print(
    f"Kích thước bảng: {final_normalized_df.shape} | "
    f"Dung lượng file: {file_size_mb:.2f} MB"
)
"""
        ),
        md(orig_md("_kp2cFwIB3TF")),
        code(
            """
# Mở file nhúng (nếu có) — đường dẫn data/ thay cho Drive
if X_embeddings is None:
    try:
        X_embeddings, y_emb = embeddings.load_embeddings(n_rows=len(final_normalized_df))
    except FileNotFoundError as exc:
        print("[info]", exc)
else:
    print(f"X_embeddings đã sẵn trong RAM: {X_embeddings.shape}")
"""
        ),
        # ------------------------------------------------------------- CV
        md(orig_md("pLg9xQFCB6T8")),
        code(
            """
# Chia phân tầng 80% Train / 20% Test — khóa chặt test_20_idx (random_state=42)
import numpy as np

df_all = train.prepare_frame(final_normalized_df)
y = df_all["label"].values.astype(int)

train_80_idx, test_20_idx = train.locked_split(y)

print(f"Tổng số mẫu sạch : {len(y):,}")
print(f"Tập Train (80%)  : {len(train_80_idx):,} mẫu (dùng cho 5-Fold CV)")
print(f"Tập Test  (20%)  : {len(test_20_idx):,} mẫu (KHÓA KÍN)\\n")
print("=== Tỷ lệ nhãn trên 80% Train (Chưa chạm Test) ===")
print(df_all.iloc[train_80_idx]["Email Type"].value_counts(normalize=True).round(4))
"""
        ),
        md(orig_md("TukEtPzHLM5n")),
        code(
            """
# NHÁNH 1: 5-Fold CV thuần Text (Binary / TF-IDF / BGE-512) — logic trong package
cv1 = train.run_branch1(df_all, X_embeddings, train_80_idx, y)

print("=== TẤT CẢ KẾT QUẢ 5-FOLD CV — NHÁNH 1 (TEXT) ===")
display(cv1.summary.drop(columns=["_f1_sort", "_full_params"]))
"""
        ),
        md(orig_md("FlOmc6huLQ6-")),
        md(orig_md("3_4emrk5r9ty")),
        code(
            """
# Chuẩn hóa 5 cột metadata (log1p + MinMaxScaler) — chỉ fit trên fold train
import numpy as np
import pandas as pd
from phishing_detector.features import META_COLS

df_meta_check = df_all
X_meta = df_meta_check[META_COLS].values.astype(np.float32)

X_meta_train_raw = X_meta[train_80_idx]
X_meta_train_norm, _ = train.normalize_meta_fold(X_meta_train_raw)

check_df = pd.DataFrame({
    "Đặc trưng": META_COLS,
    "Max gốc": X_meta_train_raw.max(axis=0),
    "Mean gốc": np.round(X_meta_train_raw.mean(axis=0), 4),
    "Max sau chuẩn hóa": np.round(X_meta_train_norm.max(axis=0), 4),
    "Mean sau chuẩn hóa": np.round(X_meta_train_norm.mean(axis=0), 4),
})
display(check_df)
assert (X_meta_train_norm >= 0).all() and not np.isnan(X_meta_train_norm).any(), \\
    "Lỗi giá trị âm hoặc NaN!"
print("Xác nhận: Toàn bộ giá trị >= 0, nằm gọn trong [0, 1].")
"""
        ),
        md(orig_md("8rharVagsC4c")),
        code(
            """
# NHÁNH 2: 5-Fold CV Text + 5 Meta — logic trong package
cv2 = train.run_branch2(df_all, X_meta, X_embeddings, train_80_idx, y)
"""
        ),
        md(orig_md("Q-5TI00_sIyU")),
        code(
            """
# In toàn bộ kết quả CV của Nhánh 2
print("=== TẤT CẢ KẾT QUẢ 5-FOLD CV — NHÁNH 2 (TEXT + 5 META) ===")
display(cv2.summary.drop(columns=["_f1_sort", "_full_params"]))
"""
        ),
        md(orig_md("PxGFwJ9GstIN")),
        code(
            """
# Top 5 mô hình tốt nhất (cả 2 nhánh) & chốt 1 mô hình cuối cùng
best = train.select_best(cv1, cv2)

df_top5 = best.top5
display(df_top5.drop(columns=["_f1_sort", "_full_params"]))

print(">>> CHỐT MÔ HÌNH CUỐI CÙNG TỪ 5-FOLD CV:")
print(
    f"    - {best.branch} | {best.model_name} | {best.feature_name} | "
    f"Tham số: {best.row['Siêu tham số chọn']}"
)
print(
    f"    (Đối chiếu PA3 tốt nhất: {best.pa3_branch} | {best.pa3_feature} "
    f"- {best.pa3_params})"
)
"""
        ),
        md(orig_md("GVZnZQUCqf8U")),
        # --------------------------------------------------- final training
        md(orig_md("AdLjoKp2LUFI")),
        code(
            """
# Huấn luyện 3 phương án trên 80% Train (PA2 là mô hình chốt)
final = train.train_final(df_all, best)
"""
        ),
        md(orig_md("1372Ktk7o3g4")),
        md(orig_md("ueuH8DxGubJM")),
        code(
            """
# So sánh Train / 5-Fold CV / Test để chẩn đoán overfitting / underfitting
fit_table = evaluate.check_fit(final, cv_summary=best.combined)
"""
        ),
        md(orig_md("AlxpQtK6v9g3")),
        md(orig_md("D6AESDdmvpsq")),
        code(
            """
# Đánh giá trên 20% tập Test độc lập + ma trận nhầm lẫn
import matplotlib.pyplot as plt

report = evaluate.evaluate_test(final, cv_summary=best.combined)

evaluate.plot_confusion_matrix(report)
plt.show()
"""
        ),
        code(
            """
# Đường cong ROC và Precision-Recall: PA2 so với Baseline
evaluate.plot_roc_pr(final)
plt.show()
"""
        ),
        md(orig_md("8HrtcSJBp7TS")),
        md(orig_md("d-VTIEzgfvwg")),
        code(
            """
# Phân tích lỗi theo nhóm tín hiệu meta & độ dài văn bản
evaluate.error_analysis(final, report)
"""
        ),
        md(orig_md("ZCTEPhpZoPIb")),
        code(
            """
# Kiểm tra rò rỉ trùng lặp gần giống (Cosine >= 0.90 giữa Test và Train)
leak_stats = evaluate.leakage_check(final, report)
"""
        ),
        md(orig_md("Yr-e-8BHRxsX")),
        md(orig_md("RwI7JHvOrKa5")),
        # ------------------------------------------------------ serialization
        md("# Lưu trữ và Dự đoán trên dữ liệu mới"),
        code(
            """
# Đóng gói pipeline chốt (Vectorizer + Scaler + LogisticRegression) bằng joblib
bundle_path = pipeline.save_bundle(final)

# Nạp thử & dự đoán 2 email mẫu
bundle = pipeline.load_bundle(bundle_path)
pipeline.quick_demo(bundle)
"""
        ),
        md(
            """
Pipeline (Vectorizer + Scaler + LogisticRegression) được lưu tại
`artifacts/phishing_lr_tfidf_meta_pipeline.joblib` (đổi bằng env `PHISHING_MODEL_PATH`).
Nạp lại bằng `phishing_detector.pipeline.load_bundle()`.
"""
        ),
        code(
            """
# Dùng thử API dự đoán độc lập (thay cho việc exec() module viết ra Drive)
print(pipeline.predict_email(
    "URGENT! You won $5,000 cash. Click http://claim-prize-now.com to verify."
))
print(pipeline.predict_email(
    "Hi team, attached is the meeting notes for tomorrow morning. Thanks!"
))
"""
        ),
        # -------------------------------------------------------------- UI
        md(orig_md("1udcrLCKdW2k")),
        code(
            """
# Giao diện Gradio — thay cho cell Colab có drive.mount
# Cài trước:  uv sync      (muốn link công khai: demo.launch(share=True))
from phishing_detector import app

demo = app.build_ui()
demo.launch(share=False, debug=False)   # đặt share=True nếu cần link public
"""
        ),
    ]

    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "title": "Phishing Email Detector — portable notebook",
    }

    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if ORIGINAL != ARCHIVE and ORIGINAL.exists() and not ARCHIVE.exists():
        shutil.copy2(ORIGINAL, ARCHIVE)
        print(f"archived original -> {ARCHIVE}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(OUTPUT))
    print(f"wrote {OUTPUT} ({len(cells)} cells)")


if __name__ == "__main__":
    build()

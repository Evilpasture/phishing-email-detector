"""Held-out test evaluation, error analysis and leakage checks.

Ported from the original notebook cells:
  * test-set scoring of PA1/PA2/PA3 + confusion matrix,
  * error breakdown by meta-signal group and text length,
  * near-duplicate (cosine >= 0.90) leakage audit between Train and Test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack as sp_hstack
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .features import META_COLS
from .train import FinalModel


@dataclass
class TestReport:
    summary: pd.DataFrame
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray
    delta_f1_vs_baseline: float
    fnr: float
    fpr: float


def evaluate_test(final: FinalModel, cv_summary: pd.DataFrame | None = None) -> TestReport:
    """Score all three options on the locked 20% test split."""
    te = final.test_20_idx
    y_test = final.y[te]

    X_te_meta_csr = csr_matrix(
        final.scaler_final.transform(np.log1p(np.maximum(0.0, final.X_meta[te])))
    )
    X_test_final = sp_hstack(
        [final.vec_final.transform(final.X_text[te]), X_te_meta_csr]
    ).tocsr()
    X_test_pa3 = sp_hstack(
        [final.bin_vec_pa3.transform(final.X_text[te]), X_te_meta_csr]
    ).tocsr()

    y_base_pred = final.baseline_model.predict(X_test_final)
    y_base_prob = final.baseline_model.predict_proba(X_test_final)[:, 1]

    y_pred = final.final_model.predict(X_test_final)
    y_prob = final.final_model.predict_proba(X_test_final)[:, 1]

    y_pa3_pred = final.pa3_model.predict(X_test_pa3)
    y_pa3_prob = final.pa3_model.predict_proba(X_test_pa3)[:, 1]

    def get_cv_metric(prefix: str, col: str, fallback: str) -> str:
        if cv_summary is not None and col in cv_summary.columns:
            sub = cv_summary[cv_summary["Phương án mô hình"].str.startswith(prefix)]
            if len(sub) > 0:
                return sub.iloc[0][col]
        return fallback

    summary = pd.DataFrame(
        [
            {
                "Phương án": "PA1: Baseline (Luôn đoán Phishing)",
                "Đặc trưng": "Constant = 1",
                "F1 CV (Mean ± Std)": get_cv_metric("PA1:", "Val F1 (Mean ± Std)", "0.5443 ± 0.0001"),
                "F1 Test": f"{f1_score(y_test, y_base_pred, zero_division=0):.4f}",
                "ROC-AUC Test": f"{roc_auc_score(y_test, y_base_prob):.4f}",
                "Accuracy Test": f"{accuracy_score(y_test, y_base_pred):.4f}",
                "Precision Test": f"{precision_score(y_test, y_base_pred, zero_division=0):.4f}",
                "Recall Test": f"{recall_score(y_test, y_base_pred, zero_division=0):.4f}",
                "Ghi chú": "Mô hình mốc",
            },
            {
                "Phương án": "PA2: Logistic Regression",
                "Đặc trưng": "TF-IDF + 5 Meta (C=5.0)",
                "F1 CV (Mean ± Std)": get_cv_metric("PA2:", "Val F1 (Mean ± Std)", "0.9713 ± 0.0063"),
                "F1 Test": f"{f1_score(y_test, y_pred, zero_division=0):.4f}",
                "ROC-AUC Test": f"{roc_auc_score(y_test, y_prob):.4f}",
                "Accuracy Test": f"{accuracy_score(y_test, y_pred):.4f}",
                "Precision Test": f"{precision_score(y_test, y_pred, zero_division=0):.4f}",
                "Recall Test": f"{recall_score(y_test, y_pred, zero_division=0):.4f}",
                "Ghi chú": "MÔ HÌNH CHỐT",
            },
            {
                "Phương án": "PA3: Multinomial Naive Bayes",
                "Đặc trưng": "Binary + 5 Meta",
                "F1 CV (Mean ± Std)": get_cv_metric("PA3:", "Val F1 (Mean ± Std)", "0.9586 ± 0.0054"),
                "F1 Test": f"{f1_score(y_test, y_pa3_pred, zero_division=0):.4f}",
                "ROC-AUC Test": f"{roc_auc_score(y_test, y_pa3_prob):.4f}",
                "Accuracy Test": f"{accuracy_score(y_test, y_pa3_pred):.4f}",
                "Precision Test": f"{precision_score(y_test, y_pa3_pred, zero_division=0):.4f}",
                "Recall Test": f"{recall_score(y_test, y_pa3_pred, zero_division=0):.4f}",
                "Ghi chú": "Chỉ báo cáo, không đổi chốt",
            },
        ]
    )

    delta_f1 = f1_score(y_test, y_pred) - f1_score(y_test, y_base_pred)
    print(summary.to_string(index=False))
    print(
        f"\n-> Cải thiện của PA2 (Chốt) so với PA1 (Baseline): "
        f"+{delta_f1:.4f} điểm F1 (+{delta_f1 * 100:.2f} điểm phần trăm)."
    )

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fnr = fn / (fn + tp)
    fpr = fp / (tn + fp)
    print(f"-> Tỷ lệ bỏ sót Phishing (FNR = FN / Tổng Phishing) : {fn} / {fn + tp} = {fnr:.2%}")
    print(f"-> Tỷ lệ báo nhầm Safe   (FPR = FP / Tổng Safe)     : {fp} / {tn + fp} = {fpr:.2%}\n")

    return TestReport(
        summary=summary,
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        delta_f1_vs_baseline=delta_f1,
        fnr=fnr,
        fpr=fpr,
    )


def plot_confusion_matrix(report: TestReport, save_path=None):
    """Confusion-matrix heatmap of the chosen PA2 model (returns the Axes)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(report.y_true, report.y_pred)
    cm_percent = cm / cm.sum() * 100
    annot_labels = np.array(
        [
            [f"{val:,}\n({pct:.2f}%)" for val, pct in zip(row_val, row_pct)]
            for row_val, row_pct in zip(cm, cm_percent)
        ]
    )
    ax = sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Dự đoán: Safe (0)", "Dự đoán: Phishing (1)"],
        yticklabels=["Thực tế: Safe (0)", "Thực tế: Phishing (1)"],
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_title(
        "Confusion Matrix — PA2: Logistic Regression (Tập Test 20%)",
        fontsize=12,
        pad=10,
    )
    plt.tight_layout()
    if save_path is not None:
        from pathlib import Path

        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, dpi=150)
    return ax


def _pa2_matrix(final: FinalModel, idx: np.ndarray):
    """PA2 features (TF-IDF + 5 meta) for the given rows, using the fitted transforms."""
    meta = csr_matrix(
        final.scaler_final.transform(np.log1p(np.maximum(0.0, final.X_meta[idx])))
    )
    return sp_hstack([final.vec_final.transform(final.X_text[idx]), meta]).tocsr()


def check_fit(final: FinalModel, cv_summary: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compare PA2 on Train / 5-Fold CV / Test to diagnose over- or underfitting.

    The CV row is included only when `cv_summary` (e.g. `best.combined`) is given.
    """
    def score(name: str, idx: np.ndarray) -> dict:
        X, y = _pa2_matrix(final, idx), final.y[idx]
        pred = final.final_model.predict(X)
        prob = final.final_model.predict_proba(X)[:, 1]
        return {
            "Tập dữ liệu": name,
            "F1-Score": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, prob),
            "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
        }

    rows = [score("Train (80% - sau refit)", final.train_80_idx)]
    if cv_summary is not None:
        row = cv_summary[
            cv_summary["Phương án mô hình"].str.contains("PA2")
            & cv_summary["Phương pháp đặc trưng"].str.contains("TF-IDF + 5 Meta", regex=False)
        ].iloc[0]
        cv = {"Tập dữ liệu": "5-Fold CV (Val Mean)"}
        for key, col in [
            ("F1-Score", "Val F1 (Mean ± Std)"),
            ("ROC-AUC", "Val ROC-AUC"),
            ("Accuracy", "Val Accuracy"),
            ("Precision", "Val Precision"),
            ("Recall", "Val Recall"),
        ]:
            cv[key] = float(row[col].split()[0])
        rows.append(cv)
    rows.append(score("Test (20% - độc lập)", final.test_20_idx))

    table = pd.DataFrame(rows).round(4)
    print("=== ĐỐI CHIẾU TRAIN vs CV VALIDATION vs TEST (PA2: Logistic Regression) ===")
    print(table.to_string(index=False))

    f1 = table["F1-Score"].tolist()
    f1_train, f1_val = f1[0], f1[1]  # without CV, the second row is Test
    print(f"\n-> Chênh lệch Train F1 - Test F1 : {f1_train - f1[-1]:+.4f}")
    if f1_train < 0.85 and f1_val < 0.85:
        print("Chẩn đoán: Mô hình có dấu hiệu CHƯA HỌC ĐỦ (Underfitting).")
    elif f1_train - f1_val > 0.03:
        print("Chẩn đoán: Mô hình có dấu hiệu HỌC VẸT nhẹ/vừa (Overfitting) trên tập Train.")
    else:
        print("Chẩn đoán: Mô hình KHỚP TỐT (Good Fit).")
    return table


def plot_roc_pr(final: FinalModel, save_path=None):
    """ROC and Precision-Recall curves on the test split: baseline vs PA2."""
    import matplotlib.pyplot as plt

    X, y = _pa2_matrix(final, final.test_20_idx), final.y[final.test_20_idx]
    models = [
        ("PA1: Baseline (Luôn đoán Phishing)", final.baseline_model, "--", "gray"),
        ("PA2: Logistic Regression (Chốt)", final.final_model, "-", "#1f77b4"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, model, ls, color in models:
        prob = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, prob)
        axes[0].plot(fpr, tpr, ls, color=color, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.4f})")
        prec, rec, _ = precision_recall_curve(y, prob)
        ap = average_precision_score(y, prob)
        axes[1].plot(rec, prec, ls, color=color, lw=2, label=f"{name} (AP = {ap:.4f})")

    axes[0].set_title("A. Đường cong ROC trên tập Test", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_title("B. Đường cong Precision-Recall trên tập Test", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    for ax, loc in zip(axes, ["lower right", "lower left"]):
        ax.legend(loc=loc)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        from pathlib import Path

        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
    return axes


def error_analysis(final: FinalModel, report: TestReport) -> None:
    """Error breakdown by meta-signal group and text length + sample errors."""
    df_err = final.df.iloc[final.test_20_idx].copy().reset_index(drop=True)
    df_err["y_true"] = report.y_true
    df_err["y_pred"] = report.y_pred
    df_err["y_prob"] = report.y_prob
    df_err["is_error"] = (df_err["y_true"] != df_err["y_pred"]).astype(int)
    df_err["word_count"] = df_err["stripped_text_body"].apply(lambda s: len(s.split()))

    has_meta = df_err[META_COLS].sum(axis=1) > 0
    df_err["Nhóm dữ liệu"] = np.select(
        [
            (df_err["y_true"] == 1) & (~has_meta),
            (df_err["y_true"] == 1) & (has_meta),
            (df_err["y_true"] == 0) & (has_meta),
            (df_err["y_true"] == 0) & (~has_meta),
        ],
        [
            "1. Phishing KHÔNG có tín hiệu Meta (thuần chữ)",
            "2. Phishing CÓ ít nhất 1 tín hiệu Meta",
            "3. Safe CÓ ít nhất 1 tín hiệu Meta",
            "4. Safe KHÔNG có tín hiệu Meta (thuần chữ)",
        ],
        default="Khác",
    )

    grp_meta = (
        df_err.groupby("Nhóm dữ liệu")
        .agg(Tổng_mẫu=("is_error", "count"), Số_ca_sai=("is_error", "sum"))
        .reset_index()
    )
    grp_meta["Tỷ_lệ_sai (%)"] = (
        grp_meta["Số_ca_sai"] / grp_meta["Tổng_mẫu"] * 100
    ).round(2)
    grp_meta = grp_meta.sort_values("Tỷ_lệ_sai (%)", ascending=False)

    df_err["Nhóm độ dài"] = pd.cut(
        df_err["word_count"],
        bins=[-1, 19, 100, 10**9],
        labels=["Ngắn (< 20 từ)", "Trung bình (20–100 từ)", "Dài (> 100 từ)"],
    )
    grp_len = (
        df_err.groupby("Nhóm độ dài", observed=False)
        .agg(Tổng_mẫu=("is_error", "count"), Số_ca_sai=("is_error", "sum"))
        .reset_index()
    )
    grp_len["Tỷ_lệ_sai (%)"] = (
        grp_len["Số_ca_sai"] / grp_len["Tổng_mẫu"] * 100
    ).round(2)

    print(grp_meta.to_string(index=False))
    print("\n--- Phân rã tỷ lệ lỗi theo độ dài văn bản ---")
    print(grp_len.to_string(index=False))

    sample_errors = pd.concat(
        [
            df_err[(df_err["y_true"] == 1) & (df_err["y_pred"] == 0)].head(3),
            df_err[(df_err["y_true"] == 0) & (df_err["y_pred"] == 1)].head(2),
        ]
    )
    for _, r in sample_errors.iterrows():
        err_type = (
            "BỎ SÓT LỪA ĐẢO (FN)" if r["y_true"] == 1 else "BÁO NHẦM AN TOÀN (FP)"
        )
        snippet = r["stripped_text_body"][:180].replace("\n", " ")
        print(
            f"[{err_type}] Prob_Phishing={r['y_prob']:.2%} | words={r['word_count']} | "
            f"links={r['link_count']}, money={r['money_count']}, html={r['html_count']}"
        )
        print(f'   Nội dung trích đoạn: "{snippet}..."\n')


def leakage_check(final: FinalModel, report: TestReport) -> dict:
    """Near-duplicate cosine-similarity audit between Train and Test."""
    X_tr = final.vec_final.transform(final.X_text[final.train_80_idx])
    X_te = final.vec_final.transform(final.X_text[final.test_20_idx])

    max_sims = np.zeros(X_te.shape[0], dtype=np.float32)
    batch_sz = 500
    for start in range(0, X_te.shape[0], batch_sz):
        end = min(start + batch_sz, X_te.shape[0])
        sim_block = (X_te[start:end] @ X_tr.T).toarray()
        max_sims[start:end] = sim_block.max(axis=1)

    near_90 = max_sims >= 0.90
    near_95 = max_sims >= 0.95
    mask_clean = ~near_90
    f1_non_dup = f1_score(report.y_true[mask_clean], report.y_pred[mask_clean])
    f1_full = f1_score(report.y_true, report.y_pred)

    print(
        f" - Số email Test có độ tương đồng Cosine >= 0.95 với Train : "
        f"{near_95.sum():,} / {len(report.y_true):,} ({near_95.mean():.2%})"
    )
    print(
        f" - Số email Test có độ tương đồng Cosine >= 0.90 với Train : "
        f"{near_90.sum():,} / {len(report.y_true):,} ({near_90.mean():.2%})"
    )
    print(
        f" - F1-Score của PA2 trên nhóm email KHÔNG trùng lặp (< 0.90): "
        f"{f1_non_dup:.4f} (so với toàn Test: {f1_full:.4f})"
    )
    return {
        "near_90_count": int(near_90.sum()),
        "near_95_count": int(near_95.sum()),
        "f1_non_duplicate": float(f1_non_dup),
        "f1_full": float(f1_full),
    }

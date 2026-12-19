"""Model selection (5-Fold CV, two branches) and final training.

Ported faithfully from the original notebook cells:
  * locked 80/20 stratified split (random_state=42),
  * Nhánh 1: text-only features  (Binary / TF-IDF / BGE-512),
  * Nhánh 2: text + 5 behavioural meta features (log1p + MinMaxScaler per fold),
  * inner 3-fold hyper-parameter search, outer 5-fold evaluation,
  * final fit of the chosen pipeline on the full 80% train split.
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack as sp_hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler

from . import config
from .features import META_COLS

# Hyper-parameter grids (identical to the notebook)
LR_GRID = [{"C": c, "max_iter": 1000, "random_state": 42} for c in [0.5, 1.0, 2.0, 5.0]]
NB_GRID = [
    {"alpha": a, "fit_prior": fp}
    for a in [0.001, 0.01, 0.1, 0.5, 1.0]
    for fp in [True, False]
]


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------
def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add the binary label column used throughout training."""
    out = df.copy()
    out["stripped_text_body"] = out["stripped_text_body"].fillna("").astype(str)
    out["label"] = (out["Email Type"] == "Phishing Email").astype(int)
    return out


def locked_split(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The locked 80/20 stratified split (never changes across the project)."""
    return train_test_split(
        np.arange(len(y)),
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )


def normalize_meta_fold(
    X_tr_meta: np.ndarray, X_va_meta: np.ndarray | None = None
):
    """log1p + MinMaxScaler([0,1]) fitted on the fold-train only (no leakage)."""
    X_tr_log = np.log1p(np.maximum(0.0, X_tr_meta))
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    X_tr_scaled = scaler.fit_transform(X_tr_log)
    if X_va_meta is not None:
        X_va_scaled = scaler.transform(np.log1p(np.maximum(0.0, X_va_meta)))
        return X_tr_scaled, X_va_scaled, scaler
    return X_tr_scaled, scaler


def make_nonneg_embeddings(X_embeddings: np.ndarray) -> np.ndarray:
    """Positive/negative split (1,536 dims, non-negative) for MultinomialNB."""
    return np.hstack([np.maximum(0.0, X_embeddings), np.maximum(0.0, -X_embeddings)])


def _tune_inner_cv(model_cls, param_grid, X_tr, y_tr, inner_skf):
    best_f1, best_p = -1.0, param_grid[0]
    inner_splits = list(inner_skf.split(X_tr, y_tr))
    for p in param_grid:
        scores = [
            f1_score(
                y_tr[iv],
                model_cls(**p).fit(X_tr[it], y_tr[it]).predict(X_tr[iv]),
                zero_division=0,
            )
            for it, iv in inner_splits
        ]
        mean_f1 = float(np.mean(scores))
        if mean_f1 > best_f1:
            best_f1, best_p = mean_f1, p
    return best_p


def _summarize(records: dict, params_history: dict) -> pd.DataFrame:
    """Fold records -> ranked summary DataFrame (shared by both branches)."""
    rows = []
    for (m_name, f_name), fold_list in records.items():
        df_fold = pd.DataFrame(fold_list)
        selected_params = dict(Counter(params_history[(m_name, f_name)]).most_common(1)[0][0])
        display_params = {
            k: v for k, v in selected_params.items() if k not in ["max_iter", "random_state"]
        }
        roc_str = (
            f"{df_fold['ROC-AUC'].mean():.4f} ± {df_fold['ROC-AUC'].std():.4f}"
            if "ROC-AUC" in df_fold.columns
            else "—"
        )
        rows.append(
            {
                "Phương án mô hình": m_name,
                "Phương pháp đặc trưng": f_name,
                "Val F1 (Mean ± Std)": (
                    f"{df_fold['F1-Score'].mean():.4f} ± {df_fold['F1-Score'].std():.4f}"
                ),
                "Val ROC-AUC": roc_str,
                "Val Accuracy": (
                    f"{df_fold['Accuracy'].mean():.4f} ± {df_fold['Accuracy'].std():.4f}"
                ),
                "Val Precision": (
                    f"{df_fold['Precision'].mean():.4f} ± {df_fold['Precision'].std():.4f}"
                ),
                "Val Recall": (
                    f"{df_fold['Recall'].mean():.4f} ± {df_fold['Recall'].std():.4f}"
                ),
                "Siêu tham số chọn": str(display_params),
                "_f1_sort": df_fold["F1-Score"].mean(),
                "_full_params": selected_params,
            }
        )
    return pd.DataFrame(rows).sort_values("_f1_sort", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Branch 1 — text only
# ---------------------------------------------------------------------------
@dataclass
class CVResult:
    records: dict
    params_history: dict
    summary: pd.DataFrame


def run_branch1(
    df_text: pd.DataFrame,
    X_embeddings: np.ndarray | None,
    train_80_idx: np.ndarray,
    y: np.ndarray,
    verbose: bool = True,
) -> CVResult:
    """5-Fold CV for the text-only branch (Binary / TF-IDF / BGE-512)."""
    t0 = time.time()
    warnings.filterwarnings("ignore")

    X_text = df_text["stripped_text_body"].values
    y_train_80 = y[train_80_idx]

    feature_names = ["1. Binary (Text)", "2. TF-IDF (Text)"]
    if X_embeddings is not None:
        feature_names.append("3. BGE-512 (Text)")

    model_names = [
        "PA1: Baseline (Tỷ lệ lớp dương)",
        "PA2: Logistic Regression",
        "PA3: Multinomial Naive Bayes",
    ]

    skf = StratifiedKFold(
        n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    inner_skf = StratifiedKFold(
        n_splits=config.N_INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )

    base_key = ("PA1: Baseline (Tỷ lệ lớp dương)", "— (Chỉ dùng tỷ lệ nhãn Train)")
    records = {base_key: []}
    params_history = {base_key: []}
    for m in model_names[1:]:
        for f in feature_names:
            records[(m, f)] = []
            params_history[(m, f)] = []

    X_embeddings_nonneg = (
        make_nonneg_embeddings(X_embeddings) if X_embeddings is not None else None
    )

    for fold, (rel_tr, rel_va) in enumerate(skf.split(train_80_idx, y_train_80), 1):
        tr_idx, va_idx = train_80_idx[rel_tr], train_80_idx[rel_va]
        y_tr, y_va = y[tr_idx], y[va_idx]

        bin_vec = CountVectorizer(binary=True, max_features=5000)
        X_tr_bin = bin_vec.fit_transform(X_text[tr_idx])
        X_va_bin = bin_vec.transform(X_text[va_idx])

        tfidf_vec = TfidfVectorizer(max_features=5000)
        X_tr_tfidf = tfidf_vec.fit_transform(X_text[tr_idx])
        X_va_tfidf = tfidf_vec.transform(X_text[va_idx])

        # PA1: baseline (stratified dummy fitted on fold-train)
        base_clf = DummyClassifier(
            strategy="stratified", random_state=config.RANDOM_STATE + fold
        ).fit(X_tr_bin, y_tr)
        records[base_key].append(
            {
                "Fold": fold,
                "Accuracy": accuracy_score(y_va, base_clf.predict(X_va_bin)),
                "ROC-AUC": roc_auc_score(y_va, base_clf.predict_proba(X_va_bin)[:, 1]),
                "Precision": precision_score(
                    y_va, base_clf.predict(X_va_bin), zero_division=0
                ),
                "Recall": recall_score(y_va, base_clf.predict(X_va_bin), zero_division=0),
                "F1-Score": f1_score(y_va, base_clf.predict(X_va_bin), zero_division=0),
                "Best Params": "{'strategy': 'stratified'}",
            }
        )
        params_history[base_key].append((("strategy", "stratified"),))

        fold_features = {
            "1. Binary (Text)": (X_tr_bin, X_va_bin, X_tr_bin, X_va_bin),
            "2. TF-IDF (Text)": (X_tr_tfidf, X_va_tfidf, X_tr_tfidf, X_va_tfidf),
        }
        if X_embeddings is not None:
            fold_features["3. BGE-512 (Text)"] = (
                X_embeddings[tr_idx],
                X_embeddings[va_idx],
                X_embeddings_nonneg[tr_idx],
                X_embeddings_nonneg[va_idx],
            )

        for f_name, (X_tr_lr, X_va_lr, X_tr_nb, X_va_nb) in fold_features.items():
            bp_lr = _tune_inner_cv(LogisticRegression, LR_GRID, X_tr_lr, y_tr, inner_skf)
            clf_lr = LogisticRegression(**bp_lr).fit(X_tr_lr, y_tr)
            records[("PA2: Logistic Regression", f_name)].append(
                {
                    "Fold": fold,
                    "Accuracy": accuracy_score(y_va, clf_lr.predict(X_va_lr)),
                    "ROC-AUC": roc_auc_score(y_va, clf_lr.predict_proba(X_va_lr)[:, 1]),
                    "Precision": precision_score(y_va, clf_lr.predict(X_va_lr), zero_division=0),
                    "Recall": recall_score(y_va, clf_lr.predict(X_va_lr), zero_division=0),
                    "F1-Score": f1_score(y_va, clf_lr.predict(X_va_lr), zero_division=0),
                    "Best Params": str({"C": bp_lr["C"]}),
                }
            )
            params_history[("PA2: Logistic Regression", f_name)].append(
                tuple(sorted(bp_lr.items()))
            )

            bp_nb = _tune_inner_cv(MultinomialNB, NB_GRID, X_tr_nb, y_tr, inner_skf)
            clf_nb = MultinomialNB(**bp_nb).fit(X_tr_nb, y_tr)
            records[("PA3: Multinomial Naive Bayes", f_name)].append(
                {
                    "Fold": fold,
                    "Accuracy": accuracy_score(y_va, clf_nb.predict(X_va_nb)),
                    "ROC-AUC": roc_auc_score(y_va, clf_nb.predict_proba(X_va_nb)[:, 1]),
                    "Precision": precision_score(y_va, clf_nb.predict(X_va_nb), zero_division=0),
                    "Recall": recall_score(y_va, clf_nb.predict(X_va_nb), zero_division=0),
                    "F1-Score": f1_score(y_va, clf_nb.predict(X_va_nb), zero_division=0),
                    "Best Params": str(bp_nb),
                }
            )
            params_history[("PA3: Multinomial Naive Bayes", f_name)].append(
                tuple(sorted(bp_nb.items()))
            )

        if verbose:
            print(f"Hoàn tất Fold {fold}/{config.N_FOLDS} - Nhánh 1 Thuần Text "
                  f"({time.time() - t0:.1f}s)")

    summary = _summarize(records, params_history)
    return CVResult(records=records, params_history=params_history, summary=summary)


# ---------------------------------------------------------------------------
# Branch 2 — text + 5 behavioural meta features
# ---------------------------------------------------------------------------
def run_branch2(
    df_text: pd.DataFrame,
    X_meta: np.ndarray,
    X_embeddings: np.ndarray | None,
    train_80_idx: np.ndarray,
    y: np.ndarray,
    verbose: bool = True,
) -> CVResult:
    """5-Fold CV for the text + meta branch (with per-fold meta normalisation)."""
    t0 = time.time()
    warnings.filterwarnings("ignore")

    X_text = df_text["stripped_text_body"].values
    y_train_80 = y[train_80_idx]

    feature_names = ["1. Binary + 5 Meta", "2. TF-IDF + 5 Meta"]
    if X_embeddings is not None:
        feature_names.append("3. BGE-512 + 5 Meta")

    model_names = [
        "PA1: Baseline (Luôn đoán Phishing)",
        "PA2: Logistic Regression",
        "PA3: Multinomial Naive Bayes",
    ]

    skf = StratifiedKFold(
        n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    inner_skf = StratifiedKFold(
        n_splits=config.N_INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )

    base_key = ("PA1: Baseline (Luôn đoán Phishing)", "— (Luôn dự đoán lớp dương)")
    records = {base_key: []}
    params_history = {base_key: []}
    for m in model_names[1:]:
        for f in feature_names:
            records[(m, f)] = []
            params_history[(m, f)] = []

    X_embeddings_nonneg = (
        make_nonneg_embeddings(X_embeddings) if X_embeddings is not None else None
    )

    for fold, (rel_tr, rel_va) in enumerate(skf.split(train_80_idx, y_train_80), 1):
        tr_idx, va_idx = train_80_idx[rel_tr], train_80_idx[rel_va]
        y_tr, y_va = y[tr_idx], y[va_idx]

        X_tr_m, X_va_m, _ = normalize_meta_fold(X_meta[tr_idx], X_meta[va_idx])
        X_tr_m_csr, X_va_m_csr = csr_matrix(X_tr_m), csr_matrix(X_va_m)

        bin_vec = CountVectorizer(binary=True, max_features=5000)
        X_tr_bin = sp_hstack([bin_vec.fit_transform(X_text[tr_idx]), X_tr_m_csr]).tocsr()
        X_va_bin = sp_hstack([bin_vec.transform(X_text[va_idx]), X_va_m_csr]).tocsr()

        tfidf_vec = TfidfVectorizer(max_features=5000)
        X_tr_tfidf = sp_hstack([tfidf_vec.fit_transform(X_text[tr_idx]), X_tr_m_csr]).tocsr()
        X_va_tfidf = sp_hstack([tfidf_vec.transform(X_text[va_idx]), X_va_m_csr]).tocsr()

        # PA1: baseline — always predicts the positive class
        base_clf = DummyClassifier(strategy="constant", constant=1).fit(X_tr_bin, y_tr)
        records[base_key].append(
            {
                "Fold": fold,
                "Accuracy": accuracy_score(y_va, base_clf.predict(X_va_bin)),
                "Precision": precision_score(y_va, base_clf.predict(X_va_bin), zero_division=0),
                "Recall": recall_score(y_va, base_clf.predict(X_va_bin), zero_division=0),
                "F1-Score": f1_score(y_va, base_clf.predict(X_va_bin), zero_division=0),
                "ROC-AUC": roc_auc_score(y_va, base_clf.predict_proba(X_va_bin)[:, 1]),
                "Best Params": "{'strategy': 'constant', 'constant': 1}",
            }
        )
        params_history[base_key].append((("constant", 1), ("strategy", "constant")))

        fold_features = {
            "1. Binary + 5 Meta": (X_tr_bin, X_va_bin, X_tr_bin, X_va_bin),
            "2. TF-IDF + 5 Meta": (X_tr_tfidf, X_va_tfidf, X_tr_tfidf, X_va_tfidf),
        }
        if X_embeddings is not None:
            fold_features["3. BGE-512 + 5 Meta"] = (
                np.hstack([X_embeddings[tr_idx], X_tr_m]),
                np.hstack([X_embeddings[va_idx], X_va_m]),
                np.hstack([X_embeddings_nonneg[tr_idx], X_tr_m]),
                np.hstack([X_embeddings_nonneg[va_idx], X_va_m]),
            )

        for f_name, (X_tr_lr, X_va_lr, X_tr_nb, X_va_nb) in fold_features.items():
            bp_lr = _tune_inner_cv(LogisticRegression, LR_GRID, X_tr_lr, y_tr, inner_skf)
            clf_lr = LogisticRegression(**bp_lr).fit(X_tr_lr, y_tr)
            records[("PA2: Logistic Regression", f_name)].append(
                {
                    "Fold": fold,
                    "Accuracy": accuracy_score(y_va, clf_lr.predict(X_va_lr)),
                    "ROC-AUC": roc_auc_score(y_va, clf_lr.predict_proba(X_va_lr)[:, 1]),
                    "Precision": precision_score(y_va, clf_lr.predict(X_va_lr), zero_division=0),
                    "Recall": recall_score(y_va, clf_lr.predict(X_va_lr), zero_division=0),
                    "F1-Score": f1_score(y_va, clf_lr.predict(X_va_lr), zero_division=0),
                    "Best Params": str({"C": bp_lr["C"]}),
                }
            )
            params_history[("PA2: Logistic Regression", f_name)].append(
                tuple(sorted(bp_lr.items()))
            )

            bp_nb = _tune_inner_cv(MultinomialNB, NB_GRID, X_tr_nb, y_tr, inner_skf)
            clf_nb = MultinomialNB(**bp_nb).fit(X_tr_nb, y_tr)
            records[("PA3: Multinomial Naive Bayes", f_name)].append(
                {
                    "Fold": fold,
                    "Accuracy": accuracy_score(y_va, clf_nb.predict(X_va_nb)),
                    "ROC-AUC": roc_auc_score(y_va, clf_nb.predict_proba(X_va_nb)[:, 1]),
                    "Precision": precision_score(y_va, clf_nb.predict(X_va_nb), zero_division=0),
                    "Recall": recall_score(y_va, clf_nb.predict(X_va_nb), zero_division=0),
                    "F1-Score": f1_score(y_va, clf_nb.predict(X_va_nb), zero_division=0),
                    "Best Params": str(bp_nb),
                }
            )
            params_history[("PA3: Multinomial Naive Bayes", f_name)].append(
                tuple(sorted(bp_nb.items()))
            )

        if verbose:
            print(f"Hoàn tất Fold {fold}/{config.N_FOLDS} trên Validation "
                  f"({time.time() - t0:.1f}s)")

    summary = _summarize(records, params_history)
    return CVResult(records=records, params_history=params_history, summary=summary)


# ---------------------------------------------------------------------------
# Model selection across both branches (notebook "CELL 2")
# ---------------------------------------------------------------------------
@dataclass
class BestModel:
    branch: str
    model_name: str
    feature_name: str
    params: dict
    row: pd.Series
    top5: pd.DataFrame
    combined: pd.DataFrame
    pa3_branch: str = ""
    pa3_feature: str = ""
    pa3_params: dict = field(default_factory=dict)


def select_best(cv1: CVResult, cv2: CVResult) -> BestModel:
    """Merge both CV branches, rank by mean Val F1, lock in the winner."""
    def build_rows(result: CVResult, branch_name: str) -> list[dict]:
        rows = []
        for (m_name, f_name), fold_list in result.records.items():
            row = _summarize({(m_name, f_name): fold_list},
                             {(m_name, f_name): result.params_history[(m_name, f_name)]})
            r = row.iloc[0].to_dict()
            r["Nhánh"] = branch_name
            rows.append(r)
        return rows

    all_rows = []
    all_rows.extend(build_rows(cv1, "Nhánh 1 (Text)"))
    all_rows.extend(build_rows(cv2, "Nhánh 2 (Text + Meta)"))

    df_all_cv = (
        pd.DataFrame(all_rows).sort_values("_f1_sort", ascending=False).reset_index(drop=True)
    )
    df_top5 = df_all_cv.head(5).copy().reset_index(drop=True)
    df_top5.insert(0, "Hạng", range(1, len(df_top5) + 1))

    winner_row = df_all_cv.iloc[0]
    pa3_best_row = df_all_cv[
        df_all_cv["Phương án mô hình"] == "PA3: Multinomial Naive Bayes"
    ].iloc[0]

    return BestModel(
        branch=winner_row["Nhánh"],
        model_name=winner_row["Phương án mô hình"],
        feature_name=winner_row["Phương pháp đặc trưng"],
        params=winner_row["_full_params"],
        row=winner_row,
        top5=df_top5,
        combined=df_all_cv,
        pa3_branch=pa3_best_row["Nhánh"],
        pa3_feature=pa3_best_row["Phương pháp đặc trưng"],
        pa3_params=pa3_best_row["_full_params"],
    )


# ---------------------------------------------------------------------------
# Final training on the full 80% train split (notebook "Huấn luyện")
# ---------------------------------------------------------------------------
@dataclass
class FinalModel:
    """Everything needed to evaluate, serialize and serve the final model."""
    df: pd.DataFrame
    X_text: np.ndarray
    X_meta: np.ndarray
    y: np.ndarray
    train_80_idx: np.ndarray
    test_20_idx: np.ndarray
    vec_final: TfidfVectorizer
    bin_vec_pa3: CountVectorizer
    scaler_final: MinMaxScaler
    baseline_model: DummyClassifier
    final_model: LogisticRegression
    pa3_model: MultinomialNB
    final_params: dict
    pa3_params: dict


def train_final(
    df: pd.DataFrame,
    best: BestModel | None = None,
) -> FinalModel:
    """Fit PA1/PA2/PA3 on the locked 80% train split (PA2 is the chosen model)."""
    df_final = prepare_frame(df)
    X_text = df_final["stripped_text_body"].values
    X_meta = df_final[META_COLS].values.astype(np.float32)
    y = df_final["label"].values.astype(int)

    train_80_idx, test_20_idx = locked_split(y)
    y_train_final = y[train_80_idx]

    # Fit every transform on the 80% train split ONLY
    scaler_final = MinMaxScaler(feature_range=(0.0, 1.0))
    X_tr_meta_csr = csr_matrix(
        scaler_final.fit_transform(np.log1p(np.maximum(0.0, X_meta[train_80_idx])))
    )

    vec_final = TfidfVectorizer(max_features=5000)
    X_train_final = sp_hstack(
        [vec_final.fit_transform(X_text[train_80_idx]), X_tr_meta_csr]
    ).tocsr()

    bin_vec_pa3 = CountVectorizer(binary=True, max_features=5000)
    X_train_pa3 = sp_hstack(
        [bin_vec_pa3.fit_transform(X_text[train_80_idx]), X_tr_meta_csr]
    ).tocsr()

    baseline_model = DummyClassifier(strategy="constant", constant=1).fit(
        X_train_final, y_train_final
    )

    final_params = {"C": 5.0, "max_iter": 1000, "random_state": 42}
    final_model = LogisticRegression(**final_params).fit(X_train_final, y_train_final)

    pa3_params = best.pa3_params if best is not None else {"alpha": 0.5, "fit_prior": False}
    pa3_model = MultinomialNB(**pa3_params).fit(X_train_pa3, y_train_final)

    print(" - PA1 (Baseline)          : DummyClassifier(strategy='constant', constant=1)")
    print(f" - PA2 (Mô hình CHỐT)      : LogisticRegression({final_params}) + TF-IDF + 5 Meta")
    print(f" - PA3 (Đối chiếu báo cáo) : MultinomialNB({pa3_params}) + Binary + 5 Meta")

    return FinalModel(
        df=df_final,
        X_text=X_text,
        X_meta=X_meta,
        y=y,
        train_80_idx=train_80_idx,
        test_20_idx=test_20_idx,
        vec_final=vec_final,
        bin_vec_pa3=bin_vec_pa3,
        scaler_final=scaler_final,
        baseline_model=baseline_model,
        final_model=final_model,
        pa3_model=pa3_model,
        final_params=final_params,
        pa3_params=pa3_params,
    )

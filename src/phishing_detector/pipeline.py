"""Model serialization and standalone inference.

The bundle (TfidfVectorizer + MinMaxScaler + LogisticRegression + metadata)
is saved with joblib and can be loaded anywhere — no Colab, no Drive.
"""

from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack as sp_hstack

from . import config
from .features import FILE_PAT, HTML_PAT, LINK_PAT, MONEY_PAT, PHONE_PAT, meta_counts, strip_signals
from .train import FinalModel

# Default metrics shown when a bundle predates metric capture
FALLBACK_METRICS = {"accuracy": 0.9829, "f1_score": 0.9770, "roc_auc": 0.9980}


def save_bundle(
    final: FinalModel,
    test_metrics: dict | None = None,
    path: Path | str | None = None,
) -> Path:
    """Serialize the final pipeline (also mirrors to the legacy filename)."""
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    out = Path(path) if path is not None else config.model_bundle_path()
    out.parent.mkdir(parents=True, exist_ok=True)

    if test_metrics is None:
        te = final.test_20_idx
        X_te_meta = csr_matrix(
            final.scaler_final.transform(np.log1p(np.maximum(0.0, final.X_meta[te])))
        )
        X_te = sp_hstack(
            [final.vec_final.transform(final.X_text[te]), X_te_meta]
        ).tocsr()
        y_te = final.y[te]
        y_pred = final.final_model.predict(X_te)
        y_prob = final.final_model.predict_proba(X_te)[:, 1]
        test_metrics = {
            "accuracy": float(accuracy_score(y_te, y_pred)),
            "precision": float(precision_score(y_te, y_pred, zero_division=0)),
            "recall": float(recall_score(y_te, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_te, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_te, y_prob)),
        }

    bundle = {
        "model_name": "LogisticRegression (TF-IDF + 5 Meta)",
        "vectorizer": final.vec_final,
        "scaler": final.scaler_final,
        "model": final.final_model,
        "meta_cols": ["file_count", "link_count", "phone_count", "money_count", "html_count"],
        "params": final.final_params,
        "test_metrics": test_metrics,
    }

    joblib.dump(bundle, out)
    legacy = config.legacy_model_bundle_path()
    if legacy != out:
        joblib.dump(bundle, legacy)  # keep old filename usable

    size_kb = out.stat().st_size / 1024
    print(f"Đã lưu mô hình thành công tại: {out} ({size_kb:.1f} KB)")
    return out


def load_bundle(path: Path | str | None = None):
    """Load a saved bundle from the artifacts dir (or an explicit path)."""
    if path is not None:
        p = Path(path)
    else:
        p = config.model_bundle_path()
        if not p.exists() and config.legacy_model_bundle_path().exists():
            p = config.legacy_model_bundle_path()
    if not p.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {p}\nRun `phishing-detector train` first."
        )
    bundle = joblib.load(p)
    print(f"Đang nạp mô hình: {bundle.get('model_name', 'unknown')} ({p})")
    return bundle


def predict_email(text: str | list[str], bundle: dict | None = None) -> dict | list[dict]:
    """Predict one email (or a list) -> {ket_qua, xac_suat_gia} per email.

    Behavioural counts are extracted with the SAME regexes used in training,
    the body is stripped identically, then vectorized + scaled by the bundle.
    """
    if bundle is None:
        bundle = load_bundle()

    is_single = isinstance(text, str)
    texts = [text] if is_single else list(text)

    cleaned_texts, meta_rows = [], []
    for s in texts:
        s = str(s)
        meta_rows.append(meta_counts(s)[0].tolist())
        cleaned_texts.append(strip_signals(s))

    X_vec = sp_hstack(
        [
            bundle["vectorizer"].transform(cleaned_texts),
            csr_matrix(
                bundle["scaler"].transform(np.log1p(np.array(meta_rows, dtype=np.float32)))
            ),
        ]
    ).tocsr()

    preds = bundle["model"].predict(X_vec)
    probs = bundle["model"].predict_proba(X_vec)[:, 1]

    results = [
        {
            "ket_qua": (
                "Phishing Email (Giả / Lừa đảo)" if p == 1 else "Safe Email (Thật / An toàn)"
            ),
            "xac_suat_gia": f"{prob:.2%}",
        }
        for p, prob in zip(preds, probs)
    ]
    return results[0] if is_single else results


def quick_demo(bundle: dict | None = None) -> None:
    """Two sample predictions mirroring the notebook's smoke test."""
    if bundle is None:
        bundle = load_bundle()
    samples = [
        (
            "Mẫu 1 (Lừa đảo)",
            "URGENT! You won $5,000 cash. Click http://claim-prize-now.com or call "
            "1-800-555-0199 with invoice.zip attached.",
        ),
        (
            "Mẫu 2 (An toàn)",
            "Hi team, please review the attached meeting minutes from yesterday and "
            "let me know your thoughts before Friday.",
        ),
    ]
    for name, text in samples:
        res = predict_email(text, bundle=bundle)
        print(f"{name} -> Dự đoán: {res['ket_qua']} (Xác suất Phishing: {res['xac_suat_gia']})")

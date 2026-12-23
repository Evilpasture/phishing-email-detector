"""Command-line interface:  phishing-detector <command>  (or python -m phishing_detector)."""

from __future__ import annotations

import argparse
import sys


def _cmd_download(args: argparse.Namespace) -> int:
    from . import config, data

    config.ensure_dirs()
    dataset_dir = data.download_dataset(force_download=args.force)
    csv = dataset_dir / config.RAW_CSV_NAME
    if not csv.exists():
        hits = list(dataset_dir.rglob(config.RAW_CSV_NAME))
        csv = hits[0] if hits else None
    if csv is not None:
        print(f"Raw CSV: {csv}")
        if csv.parent.resolve() != config.data_dir().resolve():
            target = config.data_dir() / config.RAW_CSV_NAME
            if not target.exists():
                import shutil

                shutil.copy2(csv, target)
                print(f"Copied to: {target}")
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    from . import config, data

    config.ensure_dirs()
    data.prepare(save=True, raw_path=args.raw)
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    from . import config, data, embeddings

    config.ensure_dirs()
    df = data.load_normalized()
    embeddings.build_embeddings(
        df, out_path=args.out, model_name=args.model or config.EMBEDDING_MODEL_NAME
    )
    return 0


def _run_full_training(with_eval: bool = True) -> int:
    """Shared by `train` — CV on both branches, final fit, evaluation, save."""
    from . import config, data, embeddings, pipeline, train
    from .evaluate import (
        check_fit,
        error_analysis,
        evaluate_test,
        leakage_check,
        plot_confusion_matrix,
        plot_roc_pr,
    )

    config.ensure_dirs()
    df = data.load_normalized()
    df = train.prepare_frame(df)
    y = df["label"].values.astype(int)
    train_80_idx, test_20_idx = train.locked_split(y)

    print(f"Tổng số mẫu sạch : {len(y):,}")
    print(f"Tập Train (80%)  : {len(train_80_idx):,} mẫu (dùng cho 5-Fold CV)")
    print(f"Tập Test  (20%)  : {len(test_20_idx):,} mẫu (KHÓA KÍN)")

    # Embeddings are optional: without them the BGE feature rows are skipped.
    X_embeddings = None
    try:
        import numpy as np

        X_embeddings, y_emb = embeddings.load_embeddings(n_rows=len(df))
        if not np.array_equal(y, y_emb):
            raise ValueError("Thứ tự nhãn trong file nhúng không khớp dữ liệu!")
    except FileNotFoundError as exc:
        print(f"\n[info] {exc}")
        print("[info] Continuing WITHOUT the BGE-512 branch (Binary/TF-IDF only).\n")

    # --- CV: branch 1 (text only) ---
    print("\n========== NHÁNH 1: TEXT ONLY ==========")
    cv1 = train.run_branch1(df, X_embeddings, train_80_idx, y)
    print("\n=== TẤT CẢ KẾT QUẢ 5-FOLD CV — NHÁNH 1 (TEXT) ===")
    print(cv1.summary.drop(columns=["_f1_sort", "_full_params"]).to_string(index=False))

    # --- CV: branch 2 (text + meta) ---
    print("\n========== NHÁNH 2: TEXT + 5 META ==========")
    from .features import META_COLS

    X_meta = df[META_COLS].values.astype("float32")
    cv2 = train.run_branch2(df, X_meta, X_embeddings, train_80_idx, y)
    print("\n=== TẤT CẢ KẾT QUẢ 5-FOLD CV — NHÁNH 2 (TEXT + 5 META) ===")
    print(cv2.summary.drop(columns=["_f1_sort", "_full_params"]).to_string(index=False))

    # --- selection ---
    best = train.select_best(cv1, cv2)
    print("\n=== TOP 5 MÔ HÌNH TỐT NHẤT (CẢ 2 NHÁNH) ===")
    print(
        best.top5.drop(columns=["_f1_sort", "_full_params"]).to_string(index=False)
    )
    print("\n>>> CHỐT MÔ HÌNH CUỐI CÙNG TỪ 5-FOLD CV:")
    print(
        f"    - {best.branch} | {best.model_name} | {best.feature_name} | "
        f"Tham số: {best.row['Siêu tham số chọn']}"
    )

    # persist CV tables
    cv1.summary.drop(columns=["_f1_sort", "_full_params"]).to_csv(
        config.artifacts_dir() / "cv_branch1_summary.csv", index=False
    )
    cv2.summary.drop(columns=["_f1_sort", "_full_params"]).to_csv(
        config.artifacts_dir() / "cv_branch2_summary.csv", index=False
    )
    best.combined.drop(columns=["_f1_sort", "_full_params"]).to_csv(
        config.artifacts_dir() / "cv_combined_summary.csv", index=False
    )

    # --- final training ---
    print("\n========== HUẤN LUYỆN MÔ HÌNH CHỐT ==========")
    final = train.train_final(df, best)

    report = None
    if with_eval:
        print("\n========== ĐÁNH GIÁ TRÊN TẬP TEST 20% ==========")
        check_fit(final, cv_summary=best.combined)

        report = evaluate_test(final, cv_summary=best.combined)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_confusion_matrix(
            report, save_path=config.artifacts_dir() / "figures" / "confusion_matrix.png"
        )
        plot_roc_pr(final, save_path=config.artifacts_dir() / "figures" / "roc_pr.png")
        plt.close("all")

        print("\n========== PHÂN TÍCH LỖI ==========")
        error_analysis(final, report)

        print("\n========== KIỂM TRA RÒ RỈ NEAR-DUPLICATE ==========")
        leakage_check(final, report)

    # --- serialize ---
    print("\n========== LƯU TRỮ MÔ HÌNH ==========")
    metrics = None
    if report is not None:
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        metrics = {
            "accuracy": float(accuracy_score(report.y_true, report.y_pred)),
            "precision": float(precision_score(report.y_true, report.y_pred, zero_division=0)),
            "recall": float(recall_score(report.y_true, report.y_pred, zero_division=0)),
            "f1_score": float(f1_score(report.y_true, report.y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(report.y_true, report.y_prob)),
        }
    pipeline.save_bundle(final, test_metrics=metrics)

    print("\n========== SMOKE TEST INFERENCE ==========")
    pipeline.quick_demo()
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    return _run_full_training(with_eval=not args.skip_eval)


def _cmd_serve(args: argparse.Namespace) -> int:
    from . import app

    app.main(share=args.share, server_port=args.port)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from . import pipeline

    bundle = pipeline.load_bundle(args.model)
    if args.file:
        text = open(args.file, encoding="utf-8").read()
    else:
        text = args.text
    if text is None:
        print("Provide --text or --file", file=sys.stderr)
        return 2
    print(pipeline.predict_email(text, bundle=bundle))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="phishing-detector",
        description="Phishing email detection — data prep, training and serving.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("download", help="Fetch the Kaggle dataset (optional).")
    sp.add_argument("--force", action="store_true", help="Re-download even if cached.")
    sp.set_defaults(func=_cmd_download)

    sp = sub.add_parser("prepare", help="Clean raw CSV -> final_normalized_df.csv.")
    sp.add_argument("--raw", default=None, help="Path to Phishing_Email.csv.")
    sp.set_defaults(func=_cmd_prepare)

    sp = sub.add_parser("embed", help="Build BGE-512 embeddings.")
    sp.add_argument("--out", default=None, help="Output CSV path.")
    sp.add_argument("--model", default=None, help="SentenceTransformer model name.")
    sp.set_defaults(func=_cmd_embed)

    sp = sub.add_parser(
        "train", help="Run CV (both branches), final fit, evaluation, save bundle."
    )
    sp.add_argument(
        "--skip-eval", action="store_true", help="Skip test-set evaluation plots."
    )
    sp.set_defaults(func=_cmd_train)

    sp = sub.add_parser("serve", help="Launch the Gradio UI.")
    sp.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    sp.add_argument("--port", type=int, default=None, help="Server port.")
    sp.set_defaults(func=_cmd_serve)

    sp = sub.add_parser("predict", help="Predict a single email from CLI.")
    sp.add_argument("--text", default=None, help="Raw email text.")
    sp.add_argument("--file", default=None, help="Path to a text file.")
    sp.add_argument("--model", default=None, help="Explicit bundle path.")
    sp.set_defaults(func=_cmd_predict)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

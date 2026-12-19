"""BGE sentence-embedding generation and loading (optional pipeline stage).

Requires the `embed` extra:  pip install -e ".[embed]"
(torch + sentence-transformers). The rest of the repository works without it —
training simply skips the BGE feature branch when no embeddings file exists.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Chunking / pooling parameters (identical to the original notebook)
CHUNK_SIZE = 450
OVERLAP = 50
MAX_CHUNKS = 6
PRE_SLICE_CHARS = 15000
BATCH_SIZE = 128
EMBED_DIM = 768  # 384 dims x (mean + max pooling)


def _require_embed_deps():
    try:
        import torch  # noqa: F401
        from sentence_transformers import SentenceTransformer  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Embedding dependencies are missing. Install them with:\n"
            '  pip install -e ".[embed]"'
        ) from exc


def chunk_email_tokens(text: str, tokenizer, pre_slice_chars: int = PRE_SLICE_CHARS) -> list[str]:
    """Split one email into <= MAX_CHUNKS token windows (2 head + mid + 2 tail)."""
    if not isinstance(text, str) or not text.strip():
        return [""]
    if len(text) > pre_slice_chars * 3:
        mid_idx = len(text) // 2
        half_slice = pre_slice_chars // 2
        text = (
            text[:pre_slice_chars]
            + " "
            + text[mid_idx - half_slice : mid_idx + half_slice]
            + " "
            + text[-pre_slice_chars:]
        )
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) == 0:
        return [""]
    stride = CHUNK_SIZE - OVERLAP
    chunks_ids = [token_ids[i : i + CHUNK_SIZE] for i in range(0, len(token_ids), stride)]
    if len(chunks_ids) > MAX_CHUNKS:
        mid = len(chunks_ids) // 2
        selected_ids = chunks_ids[:2] + chunks_ids[mid - 1 : mid + 1] + chunks_ids[-2:]
    else:
        selected_ids = chunks_ids
    return [tokenizer.decode(ids, skip_special_tokens=True) for ids in selected_ids]


def build_embeddings(
    df: pd.DataFrame,
    out_path: Path | str | None = None,
    model_name: str = config.EMBEDDING_MODEL_NAME,
    device: str | None = None,
) -> Path:
    """Encode `df['stripped_text_body']` with BGE, pool mean+max, save CSV.

    Skips recomputation if the output file already exists (cache behaviour).
    """
    _require_embed_deps()
    import torch
    from sentence_transformers import SentenceTransformer
    from tqdm.auto import tqdm

    out = Path(out_path) if out_path is not None else config.embeddings_csv_path()
    if out.exists():
        print(f"Đã có sẵn file nhúng tại: {out}")
        print("-> Bỏ qua bước nhúng lại (xóa file để chạy lại).")
        return out

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Đang chạy nhúng {model_name} trên thiết bị: {device.upper()}")

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = 512
    tokenizer = model.tokenizer
    tokenizer.model_max_length = int(1e9)

    start_time = time.time()
    texts = df["stripped_text_body"].fillna("").astype(str).tolist()
    y = (df["Email Type"] == "Phishing Email").astype(int).values

    all_chunks, doc_boundaries = [], []
    for text in tqdm(texts, desc="Chunking"):
        chunks = chunk_email_tokens(text, tokenizer)
        start_idx = len(all_chunks)
        all_chunks.extend(chunks)
        doc_boundaries.append((start_idx, len(all_chunks)))

    chunk_embeddings = model.encode(
        all_chunks,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embed_dim = chunk_embeddings.shape[1]
    X_embeddings = np.zeros((len(texts), embed_dim * 2), dtype=np.float32)
    for idx, (s, e) in enumerate(doc_boundaries):
        embs = chunk_embeddings[s:e]
        X_embeddings[idx] = np.concatenate([np.mean(embs, axis=0), np.max(embs, axis=0)])

    out.parent.mkdir(parents=True, exist_ok=True)
    df_emb_out = pd.DataFrame(X_embeddings, columns=[f"embedding_{i}" for i in range(embed_dim * 2)])
    df_emb_out["target"] = y
    df_emb_out.to_csv(out, index=False)
    print(
        f"\nHoàn tất trong {time.time() - start_time:.2f}s | "
        f"X_embeddings shape: {X_embeddings.shape} | saved: {out}"
    )
    return out


def load_embeddings(
    path: Path | str | None = None, n_rows: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Load the embeddings CSV -> (X (n, 768) float32, y (n,) int32).

    If `n_rows` is given, assert row alignment with the feature table.
    """
    emb_path = Path(path) if path is not None else config.embeddings_csv_path()
    if not emb_path.exists():
        raise FileNotFoundError(
            f"Embeddings file not found: {emb_path}\n"
            'Run `phishing-detector embed` (needs the "embed" extra) or drop '
            "the existing CSV into the data directory."
        )
    df_emb = pd.read_csv(emb_path)
    cols = [f"embedding_{i}" for i in range(EMBED_DIM)]
    X = df_emb[cols].values.astype(np.float32)
    y = df_emb["target"].values.astype(int)
    if n_rows is not None and len(y) != n_rows:
        raise ValueError(
            f"Embedding row count ({len(y)}) does not match the feature table "
            f"({n_rows}). Re-run `phishing-detector embed` on the current data."
        )
    print(f"Đã mở File nhúng thành công: {emb_path}")
    print(f"Shape bảng: {df_emb.shape} | X_embeddings: {X.shape} | y: {y.shape}")
    return X, y

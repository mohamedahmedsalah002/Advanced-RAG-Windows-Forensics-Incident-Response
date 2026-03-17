from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def read_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must be a mapping at top level.")

    versions = cfg.get("versions", {})
    pipeline = cfg.get("pipeline", {})
    faiss_cfg = cfg.get("faiss", {})

    # .env overrides (optional)
    if os.getenv("CHUNKING_VERSION"):
        versions["CHUNKING_VERSION"] = os.getenv("CHUNKING_VERSION")
    if os.getenv("EMBEDDING_MODEL_NAME"):
        versions["EMBEDDING_MODEL_NAME"] = os.getenv("EMBEDDING_MODEL_NAME")
    if os.getenv("EMBEDDING_DIM"):
        versions["EMBEDDING_DIM"] = int(os.getenv("EMBEDDING_DIM", "0"))

    return {
        "versions": versions,
        "pipeline": pipeline,
        "faiss": faiss_cfg,
    }


def load_chunks(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def normalize_for_dedupe(text: str) -> str:
    return " ".join(text.lower().split())


def validate_and_clean(
    rows: list[dict[str, Any]],
    *,
    min_text_chars: int,
) -> list[dict[str, Any]]:
    required = {"chunk_id", "book", "text"}
    cleaned: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()
    seen_text_hashes: set[str] = set()

    for row in rows:
        if not required.issubset(row.keys()):
            continue

        text = str(row.get("text", "")).strip()
        if len(text) < min_text_chars:
            continue

        chunk_id = str(row["chunk_id"]).strip()
        if not chunk_id or chunk_id in seen_chunk_ids:
            continue

        # remove duplicates by normalized text
        key = hashlib.sha256(normalize_for_dedupe(text).encode("utf-8")).hexdigest()
        if key in seen_text_hashes:
            continue

        seen_chunk_ids.add(chunk_id)
        seen_text_hashes.add(key)
        row["text"] = text
        cleaned.append(row)

    return cleaned


def embed_texts(
    model_name: str,
    texts: list[str],
    *,
    batch_size: int,
    normalize_embeddings: bool,
) -> np.ndarray:
    model = SentenceTransformer(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=True,
    )
    if vectors.dtype != np.float32:
        vectors = vectors.astype("float32")
    return vectors


def build_faiss_index(vectors: np.ndarray, index_type: str, hnsw_m: int, hnsw_ef_construction: int) -> faiss.Index:
    dim = vectors.shape[1]
    index_type = index_type.lower()
    if index_type == "flatip":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = hnsw_ef_construction
    else:
        raise ValueError("faiss.index_type must be one of: flatip, hnsw")

    index.add(vectors)
    return index


def write_id_map(path: Path, rows: list[dict[str, Any]]) -> None:
    mapping = {str(i): row["chunk_id"] for i, row in enumerate(rows)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)


def write_metadata_db(path: Path, rows: list[dict[str, Any]]) -> None:
    conn = sqlite3.connect(path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                faiss_id INTEGER PRIMARY KEY,
                chunk_id TEXT UNIQUE NOT NULL,
                book TEXT,
                chapter TEXT,
                section TEXT,
                page_start INTEGER,
                page_end INTEGER,
                text TEXT NOT NULL,
                tokens INTEGER,
                heading_path TEXT,
                source_file TEXT
            )
            """
        )
        cur.execute("DELETE FROM chunks")

        payload = []
        for i, row in enumerate(rows):
            payload.append(
                (
                    i,
                    row.get("chunk_id"),
                    row.get("book"),
                    row.get("chapter"),
                    row.get("section"),
                    row.get("page_start"),
                    row.get("page_end"),
                    row.get("text"),
                    row.get("token_count_est"),
                    row.get("heading_path"),
                    row.get("source_file"),
                )
            )

        cur.executemany(
            """
            INSERT INTO chunks (
                faiss_id, chunk_id, book, chapter, section, page_start, page_end,
                text, tokens, heading_path, source_file
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        conn.commit()
    finally:
        conn.close()


def save_build_info(path: Path, cfg: dict[str, Any], n_rows: int, dim: int) -> None:
    meta = {
        "chunking_version": cfg["versions"].get("CHUNKING_VERSION"),
        "embedding_model_name": cfg["versions"].get("EMBEDDING_MODEL_NAME"),
        "embedding_dim": dim,
        "num_chunks_indexed": n_rows,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build embeddings + FAISS + metadata SQLite.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to config.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = read_config(args.config)

    input_chunks = PROJECT_ROOT / cfg["pipeline"]["input_chunks"]
    storage_dir = PROJECT_ROOT / cfg["pipeline"]["storage_dir"]
    storage_dir.mkdir(parents=True, exist_ok=True)

    rows = load_chunks(input_chunks)
    cleaned = validate_and_clean(rows, min_text_chars=int(cfg["pipeline"]["min_text_chars"]))
    if not cleaned:
        raise RuntimeError("No valid chunks left after validation/cleaning.")

    model_name = str(cfg["versions"]["EMBEDDING_MODEL_NAME"])
    expected_dim = int(cfg["versions"]["EMBEDDING_DIM"])
    batch_size = int(cfg["pipeline"]["batch_size"])
    normalize_embeddings = bool(cfg["pipeline"]["normalize_embeddings"])

    texts = [str(r["text"]) for r in cleaned]
    vectors = embed_texts(
        model_name,
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
    )
    n_rows, dim = vectors.shape
    if dim != expected_dim:
        raise ValueError(f"Embedding dim mismatch. Expected {expected_dim}, got {dim}.")

    index = build_faiss_index(
        vectors,
        index_type=str(cfg["faiss"]["index_type"]),
        hnsw_m=int(cfg["faiss"]["hnsw_m"]),
        hnsw_ef_construction=int(cfg["faiss"]["hnsw_ef_construction"]),
    )

    faiss_path = storage_dir / "faiss.index"
    id_map_path = storage_dir / "id_map.json"
    sqlite_path = storage_dir / "metadata.sqlite"
    build_info_path = storage_dir / "build_info.json"

    faiss.write_index(index, str(faiss_path))
    write_id_map(id_map_path, cleaned)
    write_metadata_db(sqlite_path, cleaned)
    save_build_info(build_info_path, cfg, n_rows, dim)

    print(f"Input rows: {len(rows)}")
    print(f"Indexed rows: {n_rows}")
    print(f"Vector shape: {n_rows} x {dim}")
    print(f"FAISS index: {faiss_path}")
    print(f"ID map: {id_map_path}")
    print(f"Metadata DB: {sqlite_path}")
    print(f"Build info: {build_info_path}")


if __name__ == "__main__":
    main()


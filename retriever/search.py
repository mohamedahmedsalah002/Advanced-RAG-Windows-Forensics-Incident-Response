"""
Retriever: embed a query → search FAISS → fetch metadata from SQLite.

Returns a list of RetrievedChunk objects ready for prompt building.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import yaml
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"

_model_cache: dict[str, SentenceTransformer] = {}


@dataclass
class RetrievedChunk:
    rank: int
    score: float
    chunk_id: str
    book: str
    chapter: str
    section: str
    page_start: int
    page_end: int
    text: str
    tokens: Optional[int]

    def citation(self) -> str:
        book_short = Path(self.book).stem if self.book else "Unknown"
        return f"**{book_short}** — {self.section} (pp. {self.page_start}–{self.page_end})"


class Retriever:
    def __init__(self, config_path: Path = DEFAULT_CONFIG):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        storage_dir = PROJECT_ROOT / cfg["pipeline"]["storage_dir"]
        self.model_name: str = cfg["versions"]["EMBEDDING_MODEL_NAME"]
        self.normalize: bool = bool(cfg["pipeline"]["normalize_embeddings"])

        # Prefer local model path to avoid network calls
        local_path_str = cfg["versions"].get("EMBEDDING_MODEL_LOCAL_PATH", "")
        local_path = PROJECT_ROOT / local_path_str if local_path_str else None
        self.model_path: str = str(local_path) if (local_path and local_path.exists()) else self.model_name

        self.index = faiss.read_index(str(storage_dir / "faiss.index"))
        with open(storage_dir / "id_map.json", "r", encoding="utf-8") as f:
            self.id_map: dict[str, str] = json.load(f)
        self.sqlite_path = storage_dir / "metadata.sqlite"

    def _get_model(self) -> SentenceTransformer:
        if self.model_path not in _model_cache:
            _model_cache[self.model_path] = SentenceTransformer(
                self.model_path, local_files_only=Path(self.model_path).exists()
            )
        return _model_cache[self.model_path]

    def _fetch_chunks(self, chunk_ids: list[str]) -> dict[str, dict]:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            placeholders = ",".join("?" for _ in chunk_ids)
            cur.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            )
            return {row["chunk_id"]: dict(row) for row in cur.fetchall()}
        finally:
            conn.close()

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        model = self._get_model()
        qvec = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        ).astype("float32")

        scores, ids = self.index.search(qvec, top_k)
        hits = ids[0].tolist()
        sims = scores[0].tolist()

        chunk_ids = [self.id_map[str(fid)] for fid in hits if fid >= 0 and str(fid) in self.id_map]
        rows = self._fetch_chunks(chunk_ids)

        results: list[RetrievedChunk] = []
        for rank, (fid, score) in enumerate(zip(hits, sims), start=1):
            if fid < 0:
                continue
            cid = self.id_map.get(str(fid))
            if not cid or cid not in rows:
                continue
            r = rows[cid]
            results.append(
                RetrievedChunk(
                    rank=rank,
                    score=float(score),
                    chunk_id=cid,
                    book=r.get("book", ""),
                    chapter=r.get("chapter", ""),
                    section=r.get("section", ""),
                    page_start=r.get("page_start") or 0,
                    page_end=r.get("page_end") or 0,
                    text=r.get("text", ""),
                    tokens=r.get("tokens"),
                )
            )
        return results

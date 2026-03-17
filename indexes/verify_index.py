from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import faiss
import yaml
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify FAISS + id_map + metadata.sqlite.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--query", type=str, default="windows forensic artifacts and event logs")
    parser.add_argument("--topk", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    storage_dir = PROJECT_ROOT / cfg["pipeline"]["storage_dir"]
    faiss_path = storage_dir / "faiss.index"
    id_map_path = storage_dir / "id_map.json"
    sqlite_path = storage_dir / "metadata.sqlite"
    model_name = cfg["versions"]["EMBEDDING_MODEL_NAME"]

    if not faiss_path.exists():
        raise FileNotFoundError(f"Missing {faiss_path}")
    if not id_map_path.exists():
        raise FileNotFoundError(f"Missing {id_map_path}")
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Missing {sqlite_path}")

    index = faiss.read_index(str(faiss_path))
    with open(id_map_path, "r", encoding="utf-8") as f:
        id_map = json.load(f)

    model = SentenceTransformer(model_name)
    qvec = model.encode(
        [args.query],
        convert_to_numpy=True,
        normalize_embeddings=bool(cfg["pipeline"]["normalize_embeddings"]),
    ).astype("float32")

    scores, ids = index.search(qvec, args.topk)
    hits = ids[0].tolist()
    sim = scores[0].tolist()

    conn = sqlite3.connect(sqlite_path)
    try:
        cur = conn.cursor()
        print("TopK results")
        for rank, (faiss_id, score) in enumerate(zip(hits, sim), start=1):
            if faiss_id < 0:
                continue
            chunk_id = id_map.get(str(faiss_id))
            cur.execute(
                "SELECT book, chapter, section, page_start, page_end, text FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise RuntimeError(f"chunk_id missing in sqlite: {chunk_id}")
            book, chapter, section, page_start, page_end, text = row
            preview = (text or "").replace("\n", " ")[:140]
            print(
                f"{rank}. faiss_id={faiss_id} score={score:.4f} chunk_id={chunk_id} "
                f"book={book} pages={page_start}-{page_end} section={section} preview={preview}"
            )
    finally:
        conn.close()

    print("Verification passed: FAISS -> id_map -> metadata.sqlite path works.")


if __name__ == "__main__":
    main()


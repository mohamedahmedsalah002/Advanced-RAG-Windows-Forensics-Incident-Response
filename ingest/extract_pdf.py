import json
import re
from pathlib import Path

import pdfplumber

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "chunks_raw.jsonl"


def _book_stem(path: Path) -> str:
    return path.stem


def _section_from_first_line(text: str) -> str:
    """Use first non-empty line as section heading if it looks like a title (short, no long run)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    first = lines[0]
    # Treat as heading if short enough and not mostly digits
    if len(first) <= 120 and not re.match(r"^[\d\s\.\-]+$", first):
        return first[:200]
    return ""


def extract_chunks_from_pdf(pdf_path: Path) -> list[dict]:
    chunks = []
    stem = _book_stem(pdf_path)
    book_name = pdf_path.name

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if not (text and text.strip()):
                continue
            text = text.strip()
            section = _section_from_first_line(text)
            if not section:
                section = f"Page {page_num}"

            chunk_id = f"{stem}_p{page_num}"

            chunks.append({
                "book": book_name,
                "chapter": stem,
                "section": section,
                "page_start": page_num,
                "page_end": page_num,
                "text": text,
                "chunk_id": chunk_id,
            })

    return chunks


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(
        {*(RAW_DIR.glob("*.pdf")), *(RAW_DIR.glob("*.PDF"))},
        key=lambda p: p.name.lower(),
    )
    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDFs found in {RAW_DIR}. Put your books there (data/raw/)."
        )

    all_chunks = []
    for path in pdf_paths:
        all_chunks.extend(extract_chunks_from_pdf(path))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for obj in all_chunks:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    books = ", ".join(p.name for p in pdf_paths)
    print(f"Processed: {books}")
    print(f"Wrote {len(all_chunks)} chunks to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

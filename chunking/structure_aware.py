


from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "chunks_raw.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"


_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:CHAPTER|Chapter)\s+\d+\b.*"
    r"|(?:SECTION|Section)\s+\d+(\.\d+)*\b.*"
    r"|(?:APPENDIX|Appendix)\s+[A-Z0-9]+\b.*"
    r"|\d+(\.\d+){0,4}\s+[A-Z].+"
    r")$"
)


def estimate_tokens(text: str) -> int:
    """
    Best-effort token estimation.
    - If `tiktoken` is installed, uses cl100k_base.
    - Otherwise uses a rough chars/4 heuristic.
    """
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if len(s) > 140:
        return False

    # Strong patterns (Chapter/Section/numbered headings)
    if _HEADING_RE.match(s):
        return True

    # ALL CAPS headings (avoid short noise)
    letters = sum(ch.isalpha() for ch in s)
    if letters >= 6 and s.upper() == s and len(s) <= 90:
        # avoid things like "HTTP" or "OK"
        words = re.findall(r"[A-Z]{2,}", s)
        return len(words) >= 2 or len(s) >= 16

    return False


def _looks_like_code_line(line: str) -> bool:
    s = line.rstrip("\n")
    if not s.strip():
        return False

    # Indented blocks (common in PDFs for commands/snippets)
    if re.match(r"^\s{4,}\S", s):
        return True

    # Common command prompts / Windows paths
    if re.match(r"^\s*(?:[$>]|PS>|C:\\\\|[A-Z]:\\\\)\s*\S+", s):
        return True

    # Lines that look like switches/flags or code-ish punctuation heavy
    non_alnum = sum(not ch.isalnum() and not ch.isspace() for ch in s)
    if non_alnum >= 8 and non_alnum / max(1, len(s)) > 0.18:
        return True

    return False


@dataclass(frozen=True)
class Segment:
    text: str
    page: int
    kind: str  # "heading" | "para" | "code"
    section: str  # active section heading at this point
    tokens: int


def _segments_from_page_text(page_text: str, page_num: int, fallback_section: str) -> list[Segment]:
    """
    Split a page into segments, prioritizing:
    - headings first
    - keep code-ish blocks intact
    - paragraphs otherwise
    """
    lines = page_text.splitlines()
    segments: list[Segment] = []

    active_section = fallback_section or f"Page {page_num}"

    para_buf: list[str] = []

    def flush_para() -> None:
        nonlocal para_buf
        text = "\n".join(para_buf).strip()
        para_buf = []
        if text:
            segments.append(
                Segment(
                    text=text,
                    page=page_num,
                    kind="para",
                    section=active_section,
                    tokens=estimate_tokens(text),
                )
            )

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        # blank line separates paragraphs
        if not stripped:
            flush_para()
            i += 1
            continue

        # heading line starts a new section
        if _looks_like_heading(stripped):
            flush_para()
            active_section = stripped
            segments.append(
                Segment(
                    text=stripped,
                    page=page_num,
                    kind="heading",
                    section=active_section,
                    tokens=estimate_tokens(stripped),
                )
            )
            i += 1
            continue

        # code-ish block: group consecutive code-like lines
        if _looks_like_code_line(line):
            flush_para()
            code_lines = [line]
            j = i + 1
            while j < len(lines) and _looks_like_code_line(lines[j]):
                code_lines.append(lines[j].rstrip("\n"))
                j += 1
            code_text = "\n".join(code_lines).rstrip()
            segments.append(
                Segment(
                    text=code_text,
                    page=page_num,
                    kind="code",
                    section=active_section,
                    tokens=estimate_tokens(code_text),
                )
            )
            i = j
            continue

        # otherwise paragraph content
        para_buf.append(line)
        i += 1

    flush_para()
    return segments


def _read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _carry_overlap(segments: list[Segment], overlap_tokens: int) -> list[Segment]:
    if overlap_tokens <= 0 or not segments:
        return []
    carried: list[Segment] = []
    total = 0
    for seg in reversed(segments):
        carried.append(seg)
        total += seg.tokens
        if total >= overlap_tokens:
            break
    carried.reverse()
    return carried


def chunk_segments(
    segments: list[Segment],
    *,
    min_tokens: int = 250,
    target_tokens: int = 350,
    max_tokens: int = 450,
    overlap_ratio: float = 0.12,
) -> list[dict]:
    """
    Build chunks from segments.
    - Tries to keep chunks within [min_tokens, max_tokens]
    - Uses overlap_ratio of previous chunk tokens as carryover
    - If a single segment exceeds max_tokens, emits it as a standalone chunk
    """
    out: list[dict] = []
    cur: list[Segment] = []
    cur_tokens = 0

    chunk_counter = 0

    def finalize() -> None:
        nonlocal cur, cur_tokens, chunk_counter
        if not cur:
            return

        text = "\n\n".join(seg.text for seg in cur).strip()
        if not text:
            cur = []
            cur_tokens = 0
            return

        page_start = min(seg.page for seg in cur)
        page_end = max(seg.page for seg in cur)
        # Use the most recent section heading within the chunk (best signal)
        section = ""
        for seg in cur:
            if seg.kind == "heading":
                section = seg.text
        if not section:
            section = cur[0].section

        out.append(
            {
                "page_start": page_start,
                "page_end": page_end,
                "section": section,
                "text": text,
                "token_count_est": cur_tokens,
                "chunk_id": f"c{chunk_counter:06d}",
            }
        )
        chunk_counter += 1

        # overlap
        overlap_tokens = int(cur_tokens * overlap_ratio)
        cur = _carry_overlap(cur, overlap_tokens)
        cur_tokens = sum(seg.tokens for seg in cur)

    for seg in segments:
        # Oversized segment: flush current and emit this alone
        if seg.tokens > max_tokens:
            finalize()
            out.append(
                {
                    "page_start": seg.page,
                    "page_end": seg.page,
                    "section": seg.section,
                    "text": seg.text.strip(),
                    "token_count_est": seg.tokens,
                    "chunk_id": f"c{chunk_counter:06d}",
                }
            )
            chunk_counter += 1
            continue

        # If adding seg would exceed max, decide whether to finalize
        if cur and (cur_tokens + seg.tokens) > max_tokens:
            # Prefer to end chunk if we're already reasonably sized
            if cur_tokens >= min_tokens or cur_tokens >= target_tokens:
                finalize()
            else:
                # If we're too small, still allow one more segment (soft max)
                pass

        cur.append(seg)
        cur_tokens += seg.tokens

    finalize()
    return out


def build_chunks(
    raw_rows: Iterable[dict],
    *,
    min_tokens: int = 250,
    target_tokens: int = 350,
    max_tokens: int = 450,
    overlap_ratio: float = 0.12,
) -> list[dict]:
    # sort by book then page_start (Phase 1 uses per-page rows)
    rows = sorted(raw_rows, key=lambda r: (r.get("book", ""), int(r.get("page_start", 0))))

    all_out: list[dict] = []
    global_counter = 0

    current_book: Optional[str] = None
    current_chapter: Optional[str] = None
    book_segments: list[Segment] = []

    def flush_book() -> None:
        nonlocal book_segments, all_out, global_counter, current_book, current_chapter
        if not book_segments or not current_book:
            book_segments = []
            return

        chunks = chunk_segments(
            book_segments,
            min_tokens=min_tokens,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
            overlap_ratio=overlap_ratio,
        )
        for ch in chunks:
            # prefix stable IDs with book stem + global counter
            book_stem = Path(current_book).stem
            ch["book"] = current_book
            ch["chapter"] = current_chapter or book_stem
            ch["chunk_id"] = f"{book_stem}_{global_counter:08d}"
            global_counter += 1
            all_out.append(ch)

        book_segments = []

    for r in rows:
        book = r.get("book", "")
        chapter = r.get("chapter", "") or Path(book).stem
        page_start = int(r.get("page_start", 0) or 0)
        text = (r.get("text") or "").strip()
        fallback_section = r.get("section", "") or f"Page {page_start}"

        if not book or not text or page_start <= 0:
            continue

        if current_book is None:
            current_book = book
            current_chapter = chapter
        elif book != current_book:
            flush_book()
            current_book = book
            current_chapter = chapter

        book_segments.extend(_segments_from_page_text(text, page_start, fallback_section))

    flush_book()
    return all_out


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Structure-aware chunking for Advanced RAG")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to chunks_raw.jsonl")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path to chunks.jsonl")
    p.add_argument("--min-tokens", type=int, default=250)
    p.add_argument("--target-tokens", type=int, default=350)
    p.add_argument("--max-tokens", type=int, default=450)
    p.add_argument("--overlap", type=float, default=0.12, help="Overlap ratio (0.10–0.15 recommended)")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    if not args.input.exists():
        raise FileNotFoundError(f"Input not found: {args.input}")

    raw_rows = list(_read_jsonl(args.input))
    chunks = build_chunks(
        raw_rows,
        min_tokens=args.min_tokens,
        target_tokens=args.target_tokens,
        max_tokens=args.max_tokens,
        overlap_ratio=args.overlap,
    )
    _write_jsonl(args.output, chunks)
    print(f"Wrote {len(chunks)} chunks to {args.output}")


if __name__ == "__main__":
    main()


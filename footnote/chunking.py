"""Group small segments into retrieval-sized chunks."""
import os
import json
from pathlib import Path

from footnote.utils import course_dirs, load_course

TARGET_WORDS = int(os.getenv("FOOTNOTE_CHUNK_WORDS", "150"))  # about a minute of speech
MAX_PAGES = int(os.getenv("FOOTNOTE_MAX_PAGES", "5")) or None  # notes: pages one chunk may span (0 = no limit)  
OVERLAP_SEGMENTS = 2  # repeated at the start of the next chunk

def n_words(segments: list[dict]) -> int:
    return sum(len(s["text"].split()) for s in segments)

def group(segments: list[dict], target_words: int = TARGET_WORDS, overlap: int = OVERLAP_SEGMENTS, max_pages: int | None = None) -> list[list[dict]]:
    """Group segments into chunks of about `target_words` words, with some overlap.

    With max_pages (notes only), a chunk never spans more pages than that: on sparse slide
    pages 150 words can take dozens of pages, and the citation would read "pp. 18-45".
    """
    groups, current, fresh = [], [], 0
    for seg in segments:
        if max_pages and current and seg["page"] - current[0]["page"] >= max_pages:
            if fresh:                     # close the chunk before it spans too many pages
                groups.append(current)
            current, fresh = [], 0        # and don't carry overlap past the limit
        current.append(seg)
        fresh += 1
        if n_words(current) >= target_words:
            groups.append(current)
            current = current[-overlap:] if overlap else []
            fresh = 0
    if fresh:  # leftover segments not yet in any chunk
        groups.append(current)
    return groups

def chunks_for_doc(doc: dict, course: str, document: str | None = None, 
                   document_title: str | None = None) -> list[dict]:

    kind = doc.get("kind", "text")
    if kind == "figure":   # a figure description is self-contained: one page, one chunk
        groups = [[s] for s in doc["segments"]]
    else:                  # everything else is grouped; notes chunks also stop at MAX_PAGES
        limit = MAX_PAGES if doc["source_type"] == "notes" else None
        groups = group(doc["segments"], max_pages=limit)
    # doc_id is a content hash, so the same file in two lectures would give the same ids:
    # put where the chunk comes from in front of it.
    prefix = "/".join(part for part in (course, doc["lecture"], document) if part)
    chunks = []
    for n, segs in enumerate(groups):
        first, last = segs[0], segs[-1]
        meta = {
            "course": course,
            "doc_id": doc["doc_id"],
            "lecture": doc["lecture"],
            "document": document,              # notes only: d01, d02, ...
            "document_title": document_title,  # notes only: its title in course.json
            "source_type": doc["source_type"],
            "kind": kind,
            "start": first["start"],        # video only
            "end": last["end"],             # video only
            "page_start": first["page"],    # notes only
            "page_end": last["page"],       # notes only
        }
        chunks.append({
            "id": f"{prefix}/{doc['doc_id']}-c{n:04d}",
            "text": " ".join(s["text"] for s in segs),
            "metadata": {k: v for k, v in meta.items() if v is not None},
        })
    return chunks

def processed_files(course_dir: Path) -> list[Path]:
    """The JSON files that hold segments, listed by name (convert.json lives there too).

    Sorted like the old processed/*/*.json listing, so the index is built in the same order.
    """
    processed = course_dir / "processed"
    paths = [*processed.glob("*/transcript.json"),
             *processed.glob("*/docs/*/notes.json"),
             *processed.glob("*/docs/*/figures.json")]
    return sorted(paths, key=lambda p: (p.relative_to(processed).parts[0], p.name, p.parent.name))


def load_all_chunks() -> list[dict]:
    chunks = []
    for course_dir in course_dirs():
        lectures = load_course(course_dir)["lectures"]
        for path in processed_files(course_dir):
            doc = json.loads(path.read_text())
            document = None if path.name == "transcript.json" else path.parent.name
            title = lectures.get(doc["lecture"], {}).get("docs", {}).get(document, {}).get("title")
            chunks.extend(chunks_for_doc(doc, course_dir.name, document, title))
    return chunks


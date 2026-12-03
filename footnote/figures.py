"""Describe the visual content of each lecture document's pages with a vision model.

Each described page becomes a "figure" segment in processed/lecNN/docs/dNN/figures.json.

Usage (from the Footnote folder):
    python -m footnote.figures                 # every course, every lecture
    python -m footnote.figures 6.006           # one course
    python -m footnote.figures 6.006 lec03     # one lecture
"""
import re
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
import numpy as np

from footnote import llm
from footnote.convert import ConvertError, to_pdf
from footnote.utils import (course_dirs, document_dir, lecture_dirs, lecture_documents,
                            sha256_file, write_json_atomic)

PROMPT_VERSION = 2   
RENDER_DPI = 150     # resolution of the page image sent to the model
THUMB_DPI = 30          # tiny grayscale render, only for comparing neighbouring pages
SAME_SLIDE_PIXELS = 0.03  # same title and under 3% of pixels change: an animation step
PAUSE_SECONDS = 4    # between calls, to go easy on free-tier limits
SEPARATOR = re.compile(r"^\s*-{3,}\s*$", re.MULTILINE)  # a line that is only dashes


PROMPT = """This image is one page of lecture notes or lecture slides.
Describe only what plain text extraction would miss: diagrams, figures, tables, worked
examples drawn as pictures (arrays, trees, grids, arrows, highlighted or circled values)
and math formulas. Include every number, label and value shown, and say what the figure
illustrates. Write math in LaTeX between single dollar signs.
Do not repeat ordinary paragraphs of text.

Describe each figure separately, with a line containing only --- between figures.
Start each one with a short heading naming the algorithm or idea it illustrates,
so it makes sense when read on its own. Put formulas with the figure they belong to;
formulas that belong to no figure go together in one final part.
If the page has nothing like that, reply exactly: NONE"""

def split_figures(text: str) -> list[str]:
    """One page's reply -> one piece per figure."""
    return [part.strip() for part in SEPARATOR.split(text) if part.strip()]

def page_title(page) -> str:
    """Text in the page's largest font: the title on a slide, a heading or label in notes."""
    spans = [span for block in page.get_text("dict")["blocks"]
             for line in block.get("lines", [])
             for span in line["spans"] if span["text"].strip()]
    if not spans:
        return ""
    biggest = max(span["size"] for span in spans)
    return " ".join(span["text"].strip() for span in spans if span["size"] >= biggest - 0.5)

def thumbnail(page) -> np.ndarray:
    """The page as a small grayscale image."""
    pix = page.get_pixmap(dpi=THUMB_DPI, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).astype(np.int16)

def share_changed(a: np.ndarray, b: np.ndarray) -> float:
    """Share of pixels that visibly change between two thumbnails (1.0 if sizes differ)."""
    if a.shape != b.shape:
        return 1.0
    return float((np.abs(a - b) > 32).mean())

def page_plan(doc) -> dict[int, str]:
    """For every page number: "describe", or the reason it is skipped.

    A page whose next page has the same title and looks nearly the same is a step of an
    animation: skip it, and describe the next page (which shows more) instead.
    """
    titles = [page_title(page) for page in doc]
    thumbs = [thumbnail(page) for page in doc]
    plan = {}
    for i, title in enumerate(titles):
        nxt = i + 1
        if (nxt < len(titles) and title and title == titles[nxt]
                and share_changed(thumbs[i], thumbs[nxt]) < SAME_SLIDE_PIXELS):
            plan[i + 1] = "skip: animation step (next page looks nearly the same)"          
        else:
            plan[i + 1] = "describe"
    return plan


def save(out_path: Path, info: dict, pages: list[dict]) -> int:
    segments = [
        {"id": f"{info['doc_id']}-p{p['page']:03d}-{n}", "kind": "figure",
         "start": None, "end": None, "page": p["page"], "section": None, "text": part}
        for p in pages if p["status"] == "described"
        for n, part in enumerate(split_figures(p["text"]))
    ]
    write_json_atomic(out_path, {
        **info,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pages": pages,
        "segments": segments,
    })
    return len(segments)

def process_document(course_dir: Path, lecture_id: str, doc_id: str, src: Path, 
                     plan_only: bool = False)-> None:
    label = f"{course_dir.name}/{lecture_id}/{doc_id}"
    out_dir = document_dir(course_dir, lecture_id, doc_id)
    pdf = to_pdf(src, out_dir)
    out_path = out_dir / "figures.json"
    source_hash = sha256_file(pdf)
    info = {
        "doc_id": source_hash[:12] + "-fig",  # differs from notes.json, so chunk ids can't clash
        "lecture": lecture_id,
        "source_type": "notes",
        "kind": "figure",
        "source_file": str(pdf),
        "source_sha256": source_hash,
        "prompt_version": PROMPT_VERSION,
    }

    # Reuse pages described earlier from the same PDF with the same prompt, whichever model
    # wrote them: changing models must not silently redo (and overwrite) expensive work.
    done = {}
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if all(old.get(k) == info[k] for k in ("source_sha256", "prompt_version")):
            done = {p["page"]: {"model": old.get("model"), **p}  # older files kept "model" at the top
                    for p in old["pages"] if p["status"] in ("described", "none")}

    with pymupdf.open(pdf) as doc:
        plan = page_plan(doc)
        todo = [num for num, status in plan.items() if status == "describe" and num not in done]
        if plan_only:                                                          
            skipped = sum(status != "describe" for status in plan.values())   
            print(f"{label}: {len(plan)} pages, {len(plan) - skipped} to describe "  
                  f"({len(todo)} not described yet), {skipped} skipped")      
            return                                                             
        t0, calls = time.perf_counter(), 0                                    
        print(f"{label}: {len(todo)} pages to describe" if todo else f"{label}: nothing new to describe")

        pages = []
        for page in doc:
            num = page.number + 1
            if plan[num] != "describe":
                pages.append({"page": num, "status": plan[num]})
            elif num in done:
                pages.append(done[num])
            else:
                png = page.get_pixmap(dpi=RENDER_DPI).tobytes("png")
                try:
                    reply = llm.describe_image(png, prompt=PROMPT).strip()
                except llm.LLMError as e:
                    pages.append({"page": num, "status": "failed", "error": str(e)[:200]})
                    print(f"    p{num}:  FAILED, will retry on the next run ({e})")
                    continue
                calls += 1
                if reply.rstrip(".") == "NONE":
                    pages.append({"page": num, "status": "none", "model": llm.MODEL})
                else:
                    pages.append({"page": num, "status": "described", "model": llm.MODEL,
                                  "text": reply})
                print(f"    p{num}:  {pages[-1]['status']}")
                save(out_path, info, pages)  # progress survives a crash
                if llm.RATE_LIMITED: time.sleep(PAUSE_SECONDS)

    n_segments = save(out_path, info, pages)
    described = sum(p["status"] == "described" for p in pages)
    failed = sum(p["status"] == "failed" for p in pages)
    timing = f", {(time.perf_counter() - t0) / calls:.1f} s per call" if calls else ""
    print(f"  {described} pages -> {n_segments} figure segments -> {out_path}"
          + (f"  ({failed} failed: run again to retry)" if failed else "") + timing)

def process_lecture(course_dir: Path, lecture_dir: Path, plan_only: bool = False) -> None:
    docs = lecture_documents(course_dir, lecture_dir.name)
    if not docs:
        print(f"skip {course_dir.name}/{lecture_dir.name}: no documents")
    for doc_id, src in docs:
        label = f"{course_dir.name}/{lecture_dir.name}/{doc_id}"
        if not src.exists():
            print(f"skip {label}: {src} is missing")
            continue
        try:
            process_document(course_dir, lecture_dir.name, doc_id, src, plan_only)
        except ConvertError as e:   # one bad document must not stop the others
            print(f"FAILED {label}: {e}")

def main() -> None:
    args = sys.argv[1:]  # [--plan] [course] [lecture ...]
    plan_only = "--plan" in args
    args = [a for a in args if a != "--plan"]
    course = args[0] if args else None
    for course_dir in course_dirs(course):
        for lecture_dir in lecture_dirs(course_dir, args[1:]):
            process_lecture(course_dir, lecture_dir, plan_only)


if __name__ == "__main__":
    main()

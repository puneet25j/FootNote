"""How many pages may one notes chunk span? Compare limits with the retrieval evaluation.

Usage (from the Footnote folder):  python -m scratch.page_sweep
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from footnote.chunking import group, processed_files
from footnote.utils import course_dirs

LIMITS = [0, 5, 3, 2, 1]          # 0 = no limit (today's behaviour)
WATCH = ["q16", "q17", "q19"]     # their gold notes pages were covered only by wide lec03 chunks
RESULTS_DIR = Path("eval/results")


def notes_stats(limit: int) -> tuple[int, int]:
    """Number of notes text chunks, and the most pages any of them spans."""
    count, widest = 0, 0
    for course_dir in course_dirs():
        for path in processed_files(course_dir):
            doc = json.loads(path.read_text())
            if doc["source_type"] != "notes" or doc.get("kind") == "figure":
                continue
            for g in group(doc["segments"], max_pages=limit or None):
                count += 1
                widest = max(widest, g[-1]["page"] - g[0]["page"] + 1)
    return count, widest


def run(*args: str, limit: int | None = None) -> None:
    """Run `python -m <args>` as a separate process, optionally with a page limit."""
    env = dict(os.environ)
    if limit is not None:
        env["FOOTNOTE_MAX_PAGES"] = str(limit)
    subprocess.run([sys.executable, "-m", *args], env=env, check=True)


def main() -> None:
    started = time.time()
    for limit in LIMITS:
        print(f"\n=== notes chunks span at most {limit or 'any number of'} pages ===")
        run("footnote.index", "build", limit=limit)
        run("footnote.evaluate", "retrieval", limit=limit)

    print("\n=== restoring the default index ===")
    run("footnote.index", "build")

    print(f"\n{'limit':>6} {'chunks':>7} {'widest':>7}  {'hit rate':<14} {'MRR':>6}  " + "  ".join(WATCH))
    for path in sorted(RESULTS_DIR.glob("*-retrieval.json")):
        if path.stat().st_mtime < started:
            continue  # results from before this sweep
        result = json.loads(path.read_text())
        limit = result["settings"].get("max_pages") or 0
        count, widest = notes_stats(limit)
        ranks = {row["id"]: row["rank"] for row in result["rows"]}
        summary = result["summary"]
        print(f"{limit or 'none':>6} {count:>7} {widest:>7}  {summary['retrieval_hit_rate']:<14} "
              f"{summary['mrr']:>6}  " + "  ".join(f"{str(ranks.get(q)):>3}" for q in WATCH))


if __name__ == "__main__":
    main()
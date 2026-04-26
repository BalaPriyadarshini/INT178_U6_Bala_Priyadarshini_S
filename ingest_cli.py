"""
ingest_cli.py

For the ingestion pipeline.

"""

import sys
import os
import time

# Make src importable from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()


# ─────────────────────────────────────────────────────────────
# Progress Bar Helper
# ─────────────────────────────────────────────────────────────

def render_progress(msg: str, pct: int):
    """Render a simple ASCII progress bar to stdout."""
    bar_len = 35
    filled  = int(bar_len * pct / 100)
    bar     = "█" * filled + "░" * (bar_len - filled)
    print(f"  [{bar}] {pct:3d}%  {msg}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    # Resolve filepath
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data",
            "first_50_meetings.json"
        )

    # Check file exists
    if not os.path.exists(filepath):
        print(f"\n❌ File not found: {filepath}")
        print("\nUsage:")
        print("  python ingest_cli.py")
        print("  python ingest_cli.py /path/to/first_50_meetings.json")
        print("\nPlace your dataset at:  data/first_50_meetings.json")
        sys.exit(1)

    # Header
    file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"\n{'═'*60}")
    print(f"  Meeting Notes Summarizer — Data Ingestion")
    print(f"{'═'*60}")
    print(f"  File    : {filepath}")
    print(f"  Size    : {file_size_mb:.1f} MB")
    print(f"  Started : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'═'*60}\n")

    # Run ingestion
    from backend.src.ingestion import run_ingestion

    start = time.time()
    stats = run_ingestion(filepath=filepath, progress_callback=render_progress)
    elapsed = time.time() - start

    # Summary
    print(f"\n{'═'*60}")
    print(f"  ✅  Ingestion Complete")
    print(f"{'═'*60}")
    print(f"  Meetings   : {stats.get('meetings',   0):>10,}")
    print(f"  Topics     : {stats.get('topics',     0):>10,}")
    print(f"  Utterances : {stats.get('utterances', 0):>10,}")
    print(f"  Time       : {elapsed:>9.1f}s")
    print(f"{'═'*60}")
    print(f"\n  Data stored in:")
    print(f"    meetings.db     ← SQLite (structured)")
    print(f"    chroma_store/   ← ChromaDB (vector embeddings)")
    print(f"\n  Next step:")
    print(f"    streamlit run app.py\n")


if __name__ == "__main__":
    main()
"""
ingestion.py
Orchestrates the full ingestion pipeline:
    stream JSON  →  insert SQLite  →  embed ChromaDB

"""

import os
import time
from typing import Optional, Callable

from  src.db import (
    create_tables, SessionLocal,
    insert_meeting, insert_topic, bulk_insert_utterances,
    is_already_ingested, get_ingestion_stats
)
from  src.parser import stream_parse, build_topic_text
from  src.vector_store import (
    init_collections, is_already_embedded,
    embed_topics_batch, embed_utterances_batch
)


# ─────────────────────────────────────────────────────────────
# Batch sizes
# ─────────────────────────────────────────────────────────────

# How many topics to embed in one sentence-transformers call
TOPIC_EMBED_BATCH = 32

# How many utterance chunks to embed in one sentence-transformers call
UTTERANCE_EMBED_BATCH = 64

# How many utterance rows to accumulate before committing to SQLite
# Larger = fewer commits = faster ingestion
SQL_COMMIT_EVERY = 500

# How often to print progress (every N meetings)
PROGRESS_EVERY = 10


# ─────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────

def run_ingestion(
    filepath:          str,
    progress_callback: Optional[Callable[[str, int], None]] = None
) -> dict:
    """
    Run the full ingestion pipeline from a file path.

    Args:
        filepath:
            Path to meetingbank.json on disk.

        progress_callback:
            Optional fn(message: str, percent: int)
            Called periodically so CLI or UI can show progress.

    Returns:
        dict with keys: meetings, topics, utterances
    """

    def _log(msg: str, pct: int = 0):
        """Print to console and call UI callback if provided."""
        print(f"  {msg}")
        if progress_callback:
            progress_callback(msg, pct)

    # ── Step 1: Setup ────────────────────────
    _log("🔧 Creating database tables...", 2)
    create_tables()

    _log("🔧 Initialising ChromaDB collections...", 4)
    init_collections()

    # ── Step 2: Check if already done ───────
    with SessionLocal() as session:
        if is_already_ingested(session) and is_already_embedded():
            stats = get_ingestion_stats(session)
            _log(
                f"✅ Already ingested — "
                f"{stats['meetings']:,} meetings, "
                f"{stats['topics']:,} topics, "
                f"{stats['utterances']:,} utterances. "
                f"Skipping.",
                100
            )
            return stats

    _log("📂 Starting ingestion pipeline...", 5)
    start_time = time.time()

    # ── Step 3: Accumulators ─────────────────
    meetings_done   = 0
    topics_done     = 0
    utterances_done = 0

    # Embed queues — flushed in batches for performance
    topic_embed_queue      = []
    utterance_embed_queue  = []

    # SQLite write buffer — committed in batches
    utterance_sql_buffer   = []

    # ── Step 4: Flush helpers ────────────────

    def flush_topic_embeds():
        """Send accumulated topic embed queue to ChromaDB."""
        nonlocal topic_embed_queue
        if topic_embed_queue:
            embed_topics_batch(topic_embed_queue)
            topic_embed_queue = []

    def flush_utterance_embeds():
        """Send accumulated utterance embed queue to ChromaDB."""
        nonlocal utterance_embed_queue
        if utterance_embed_queue:
            embed_utterances_batch(utterance_embed_queue)
            utterance_embed_queue = []

    def flush_sql(session):
        """Bulk insert accumulated utterance rows to SQLite."""
        nonlocal utterance_sql_buffer
        if utterance_sql_buffer:
            bulk_insert_utterances(session, utterance_sql_buffer)
            session.commit()
            utterance_sql_buffer = []

    # ── Step 5: Main ingestion loop ──────────
    with SessionLocal() as session:

        for meeting in stream_parse(filepath):

            meeting_id = meeting["meeting_id"]
            meta       = meeting["metadata"]
            date       = meeting.get("date")
            city       = meeting.get("city")

            # ── Insert meeting row ───────────
            insert_meeting(session, {
                "meeting_id":               meeting_id,
                "city":                     city,
                "date":                     date,
                "meeting_start_s":          meta.get("meeting_start_s"),
                "meeting_end_s":            meta.get("meeting_end_s"),
                "meeting_start_line":       meta.get("meeting_start_line"),
                "meeting_end_line":         meta.get("meeting_end_line"),
                "meeting_trans_word_count": meta.get("meeting_trans_word_count"),
                "topic_annotation_source":  meta.get("topic_annotation_source"),
                "timestamp_source":         meta.get("timestamp_source"),
            })

            # ── Process each topic ───────────
            for topic in meeting["topics"]:

                topic_title = topic["topic_title"]
                utterances  = topic["utterances"]

                # Insert topic row → get topic_id
                topic_id = insert_topic(session, {
                    "meeting_id":             meeting_id,
                    "topic_title":            topic_title,
                    "topic_start_s":          topic.get("topic_start_s"),
                    "topic_end_s":            topic.get("topic_end_s"),
                    "topic_start_line":       topic.get("topic_start_line"),
                    "topic_end_line":         topic.get("topic_end_line"),
                    "topic_trans_word_count": topic.get("topic_trans_word_count"),
                })

                # Queue topic-level embedding
                # Text = topic_title + all utterances concatenated
                topic_text = build_topic_text(topic_title, utterances)
                topic_embed_queue.append({
                    "id":          f"{meeting_id}__topic__{topic_id}",
                    "text":        topic_text,
                    "meeting_id":  meeting_id,
                    "topic_id":    topic_id,
                    "topic_title": topic_title,
                    "date":        date or "",
                    "city":        city or "",
                    "start_s":     topic.get("topic_start_s"),
                    "end_s":       topic.get("topic_end_s"),
                })

                # Flush topic embed queue when batch is full
                if len(topic_embed_queue) >= TOPIC_EMBED_BATCH:
                    flush_topic_embeds()

                # ── Process each utterance ───
                for utt_idx, utt in enumerate(utterances):

                    # Add utterance row to SQL buffer
                    utterance_sql_buffer.append({
                        "meeting_id": meeting_id,
                        "topic_id":   topic_id,
                        "line_id":    utt.get("line_id"),
                        "speaker":    utt.get("speaker"),
                        "start_s":    utt.get("start_s"),
                        "end_s":      utt.get("end_s"),
                        "contents":   utt["contents"],
                        "word_count": utt.get("word_count"),
                        "cum_wc":     utt.get("cum_wc"),
                    })

                    # Each chunk gets its own utterance-level embedding
                    # Long utterances were pre-split by parser.py
                    # so each chunk fits within the 512-token model limit
                    chunks = utt.get("chunks", [utt["contents"]])
                    for chunk_idx, chunk_text in enumerate(chunks):
                        chunk_id = (
                            f"{meeting_id}"
                            f"__topic_{topic_id}"
                            f"__utt_{utt_idx}"
                            f"__chunk_{chunk_idx}"
                        )
                        utterance_embed_queue.append({
                            "id":          chunk_id,
                            "text":        chunk_text,
                            "meeting_id":  meeting_id,
                            "topic_id":    topic_id,
                            "topic_title": topic_title,
                            "speaker":     utt.get("speaker") or "",
                            "date":        date or "",
                            "start_s":     utt.get("start_s"),
                            "end_s":       utt.get("end_s"),
                            "line_id":     utt.get("line_id"),
                        })

                    utterances_done += 1

                    # Flush utterance embed queue when batch is full
                    if len(utterance_embed_queue) >= UTTERANCE_EMBED_BATCH:
                        flush_utterance_embeds()

                # Flush SQL buffer periodically
                if len(utterance_sql_buffer) >= SQL_COMMIT_EVERY:
                    flush_sql(session)

                topics_done += 1

            meetings_done += 1

            # Progress report
            if meetings_done % PROGRESS_EVERY == 0:
                elapsed = time.time() - start_time
                _log(
                    f"⏳ {meetings_done} meetings | "
                    f"{topics_done:,} topics | "
                    f"{utterances_done:,} utterances | "
                    f"{elapsed:.0f}s elapsed",
                    min(5 + int(meetings_done / max(meetings_done, 1) * 80), 85)
                )

        # ── Final flush of all buffers ───────
        flush_sql(session)

    flush_topic_embeds()
    flush_utterance_embeds()

    elapsed = time.time() - start_time

    # ── Final stats ──────────────────────────
    with SessionLocal() as session:
        stats = get_ingestion_stats(session)

    _log(
        f"✅ Ingestion complete in {elapsed:.1f}s — "
        f"{stats['meetings']:,} meetings, "
        f"{stats['topics']:,} topics, "
        f"{stats['utterances']:,} utterances",
        100
    )

    return stats
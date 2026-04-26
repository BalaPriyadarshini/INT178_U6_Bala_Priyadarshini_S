"""
tools.py
LangChain Tool definitions for SQLite + ChromaDB.

"""

from typing import Optional
from langchain.tools import tool

from src.db import (
    SessionLocal,
    get_utterances,
    get_meetings_by_date,
    get_topics_for_meeting,
    get_all_meetings,
)
from src.vector_store import (
    query_topics,
    query_utterances,
)
from src.utils import seconds_to_timestamp


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

MAX_UTTERANCES = 20          # hard cap — prevents token overflow
SNIPPET_CHARS  = 400         # truncate very long utterance text


def _truncate(text: str, limit: int = SNIPPET_CHARS) -> str:
    if len(text) > limit:
        return text[:limit].rstrip() + "…"
    return text


def _format_utterances(utterances: list[dict], topic_map: dict = None) -> str:
    if not utterances:
        return "No utterances found."

    lines = []
    for u in utterances[:MAX_UTTERANCES]:
        topic_title = "Unknown Topic"
        if topic_map and u.get("topic_id") in topic_map:
            topic_title = topic_map[u["topic_id"]]

        ts = ""
        if u.get("start_s") is not None:
            ts = (
                f"{seconds_to_timestamp(u.get('start_s'))} – "
                f"{seconds_to_timestamp(u.get('end_s'))}"
            )

        lines.append(
            f"[Meeting: {u.get('meeting_id')} | "
            f"Topic: {topic_title[:80]} | "
            f"Speaker: {u.get('speaker')} | "
            f"Time: {ts}]\n"
            f"{_truncate(u.get('contents', ''))}\n"
        )

    return "\n".join(lines)


def _format_chroma_results(results: list[dict]) -> str:
    if not results:
        return "No relevant results found."

    lines = []
    for r in results:
        meta = r.get("metadata", {})

        ts = ""
        try:
            if meta.get("start_s"):
                ts = (
                    f"{seconds_to_timestamp(float(meta['start_s']))} – "
                    f"{seconds_to_timestamp(float(meta['end_s']))}"
                )
        except Exception:
            pass

        lines.append(
            f"[Meeting: {meta.get('meeting_id')} | "
            f"Date: {meta.get('date')} | "
            f"Topic: {meta.get('topic_title', '')[:80]} | "
            f"Speaker: {meta.get('speaker', '')} | "
            f"Time: {ts} | "
            f"Score: {r.get('score')}]\n"
            f"{_truncate(r.get('text', ''))}\n"
        )

    return "\n".join(lines)


# ─────────────────────────────────────────────
# TOOL 1 — Speaker Search
# ─────────────────────────────────────────────

@tool
def search_by_speaker(
    speaker: str,
    meeting_id: Optional[str] = None,
    date: Optional[str] = None,
    topic_id: Optional[int] = None,
    n_results: int = 10,
) -> str:
    """
Fetch utterances spoken by a specific speaker, optionally filtered by meeting, date, or topic.
Returns at most n_results utterances (default 10) to avoid token overflow.
For speaker + topic queries, prefer semantic_search with speaker filter instead.
"""
    if not speaker:
        return "Error: speaker is required."

    # Clamp to safe limit
    n_results = min(n_results, MAX_UTTERANCES)

    try:
        with SessionLocal() as session:
            topic_map = {}
            if meeting_id:
                for t in get_topics_for_meeting(session, meeting_id):
                    topic_map[t["id"]] = t["topic_title"]

            utterances = get_utterances(
                session,
                meeting_id=meeting_id,
                topic_id=topic_id,
                speaker=speaker,
                date=date,
            )
            # Apply limit here since get_utterances may return all
            utterances = utterances[:n_results]

        return _format_utterances(utterances, topic_map)

    except Exception as e:
        return f"Error in search_by_speaker: {e}"


# ─────────────────────────────────────────────
# TOOL 2 — Date Search
# ─────────────────────────────────────────────

@tool
def search_by_date(
    date: str,
    speaker: Optional[str] = None,
) -> str:
    """
Retrieve all meetings and topics that occurred on a given date (YYYY-MM-DD).
If speaker is provided, also fetches a sample of that speaker's utterances.
"""
    if not date:
        return "Error: date is required."

    try:
        with SessionLocal() as session:
            meetings = get_meetings_by_date(session, date)

            if not meetings:
                return f"No meetings found on {date}."

            results = []
            for m in meetings:
                mid    = m["meeting_id"]
                topics = get_topics_for_meeting(session, mid)
                topic_map = {t["id"]: t["topic_title"] for t in topics}

                topic_list = "\n".join(
                    f"- {t['topic_title'][:100]}" for t in topics
                )

                speaker_utts = ""
                if speaker:
                    utts = get_utterances(session, meeting_id=mid, speaker=speaker)
                    utts = utts[:MAX_UTTERANCES]
                    speaker_utts = "\n" + _format_utterances(utts, topic_map)

                results.append(
                    f"Meeting: {mid} | Date: {date}\n"
                    f"Topics:\n{topic_list}\n"
                    f"{speaker_utts}"
                )

        return "\n\n".join(results)

    except Exception as e:
        return f"Error in search_by_date: {e}"


# ─────────────────────────────────────────────
# TOOL 3 — Semantic Search (Chroma)
# ─────────────────────────────────────────────

@tool
def semantic_search(
    query: str,
    level: str = "utterances",
    meeting_id: Optional[str] = None,
    date: Optional[str] = None,
    speaker: Optional[str] = None,
    n_results: int = 8,
) -> str:
    """
Perform semantic (embedding-based) search over transcript data using ChromaDB.
Use this for:
  - Natural language topic queries
  - Speaker + topic combinations (pass speaker and a topic-describing query)
  - Meeting + topic combinations (pass meeting_id and query)
level: 'utterances' (default) or 'topics'
n_results: number of results to return (max 15)
"""
    if not query:
        return "Error: query is required."

    n_results = min(n_results, 15)

    try:
        if level == "topics":
            results = query_topics(
                query_text=query,
                n_results=n_results,
                meeting_id=meeting_id,
                date=date,
            )
        else:
            results = query_utterances(
                query_text=query,
                n_results=n_results,
                meeting_id=meeting_id,
                date=date,
                speaker=speaker,
            )

        return _format_chroma_results(results)

    except Exception as e:
        return f"Error in semantic_search: {e}"


# ─────────────────────────────────────────────
# TOOL 4 — Meeting Topics
# ─────────────────────────────────────────────

@tool
def get_meeting_topics(meeting_id: str) -> str:
    """
Return all topics discussed in a specific meeting with their IDs and timestamps.
Always call this first when summarizing a meeting.
"""
    if not meeting_id:
        return "Error: meeting_id is required."

    try:
        with SessionLocal() as session:
            topics = get_topics_for_meeting(session, meeting_id)

        if not topics:
            return f"No topics found for {meeting_id}"

        return "\n".join(
            f"{t['id']} - {t['topic_title']}" for t in topics
        )

    except Exception as e:
        return f"Error: {e}"


# ─────────────────────────────────────────────
# TOOL 5 — Cross Meeting Search
# ─────────────────────────────────────────────

@tool
def search_cross_meeting(
    query: str,
    speaker: str = "",
    n_results: int = 8,
) -> str:
    """
Search semantically across ALL meetings without restricting to one meeting.
Useful for global or comparative queries.
n_results: number of results (max 15).
"""
    if not query:
        return "Error: query is required."

    n_results = min(n_results, 15)

    try:
        kwargs = dict(
            query_text=query,
            n_results=n_results,
        )

        if speaker:
            kwargs["speaker"] = speaker

        results = query_utterances(**kwargs)

        return _format_chroma_results(results)

    except Exception as e:
        return f"Error in search_cross_meeting: {e}"


# ─────────────────────────────────────────────
# TOOL 6 — List Meetings
# ─────────────────────────────────────────────

@tool
def list_all_meetings() -> str:
    """
Returns a list of all meetings in the database with metadata (date, city).
Use this to discover available meeting IDs before querying a specific meeting.
"""
    try:
        with SessionLocal() as session:
            meetings = get_all_meetings(session)

        if not meetings:
            return "No meetings found."

        return "\n".join(
            f"{m['meeting_id']} | {m.get('date')} | {m.get('city')}"
            for m in meetings
        )

    except Exception as e:
        return f"Error: {e}"


# ─────────────────────────────────────────────
# TOOL REGISTRY
# ─────────────────────────────────────────────

ALL_TOOLS = [
    search_by_speaker,
    search_by_date,
    semantic_search,
    get_meeting_topics,
    search_cross_meeting,
    list_all_meetings,
]


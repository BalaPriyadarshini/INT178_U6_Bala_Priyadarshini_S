"""
parser.py
Stream-parse the large MeetingBank JSON file using ijson.

"""

import os
from typing import Generator

import ijson

from  src.utils import parse_meeting_id, needs_chunking, chunk_text, safe_float


# ─────────────────────────────────────────────────────────────
# Main Stream Parser
# ─────────────────────────────────────────────────────────────

def stream_parse(filepath: str) -> Generator[dict, None, None]:
    """
    Stream-parse meetingbank.json and yield one meeting dict at a time.

    Each yielded dict:
    {
        "meeting_id": str,
        "city":       str,
        "date":       str,          # YYYY-MM-DD or None
        "metadata":   dict,         # meeting-level stats from JSON
        "topics": [
            {
                "topic_title":            str,
                "topic_start_s":          float,
                "topic_end_s":            float,
                "topic_start_line":       float,
                "topic_end_line":         float,
                "topic_trans_word_count": float,
                "utterances": [
                    {
                        "line_id":    float,
                        "speaker":    str,
                        "start_s":    float,
                        "end_s":      float,
                        "contents":   str,
                        "word_count": float,
                        "cum_wc":     float,
                        "chunks":     [str]   # sub-chunks if utterance > 400 words
                    }
                ]
            }
        ]
    }

    Why ijson:
        The full dataset has 6 lakh+ lines.
        Python's built-in json.load() would load everything into RAM at once
        and likely crash or freeze on a normal machine.
        ijson reads the file as a stream — one key-value pair at a time —
        so memory usage stays flat regardless of file size.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    print(f"\n📂 Streaming file: {filepath}")
    print(f"   Size: {os.path.getsize(filepath) / (1024*1024):.1f} MB\n")

    with open(filepath, "rb") as f:
        # kvitems streams at MeetingBank level
        # each iteration gives (meeting_id, meeting_data)
        parser = ijson.kvitems(f, "MeetingBank")

        for meeting_id, meeting_data in parser:
            parsed = _parse_one_meeting(meeting_id, meeting_data)
            if parsed:
                yield parsed


# ─────────────────────────────────────────────────────────────
# Parse One Meeting
# ─────────────────────────────────────────────────────────────

def _parse_one_meeting(meeting_id: str, meeting_data: dict) -> dict | None:
    """
    Parse a single meeting entry from the JSON.
    Returns None if the meeting has no valid topics.
    """
    try:
        # Extract city and date from the meeting_id string
        id_parts = parse_meeting_id(meeting_id)

        # Extract meeting-level metadata block
        raw_meta = meeting_data.get("metadata", {})
        metadata = {
            "meeting_start_s":          safe_float(raw_meta.get("meeting_start_s")),
            "meeting_end_s":            safe_float(raw_meta.get("meeting_end_s")),
            "meeting_start_line":       safe_float(raw_meta.get("meeting_start_line")),
            "meeting_end_line":         safe_float(raw_meta.get("meeting_end_line")),
            "meeting_trans_word_count": safe_float(raw_meta.get("meeting_trans_word_count")),
            "topic_annotation_source":  raw_meta.get("topic_annotation_source", ""),
            "timestamp_source":         raw_meta.get("timestamp_source", ""),
        }

        # Parse all topics within this meeting
        raw_topics = meeting_data.get("topics", {})
        topics     = _parse_topics(raw_topics)

        # Skip meetings with no usable content
        if not topics:
            return None

        return {
            "meeting_id": meeting_id,
            "city":       id_parts["city"],
            "date":       id_parts["date"],
            "metadata":   metadata,
            "topics":     topics,
        }

    except Exception as e:
        print(f"  ⚠️  Skipping meeting '{meeting_id}': {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Parse Topics
# ─────────────────────────────────────────────────────────────

def _parse_topics(raw_topics: dict) -> list[dict]:
    """
    Parse all topics within a meeting.
    Each topic key in the JSON is the full topic title string.
    """
    topics = []

    for topic_title, topic_data in raw_topics.items():
        try:
            utterances = _parse_utterances(topic_data.get("transcripts", []))

            topics.append({
                "topic_title":            topic_title,
                "topic_start_s":          safe_float(topic_data.get("topic_start_s")),
                "topic_end_s":            safe_float(topic_data.get("topic_end_s")),
                "topic_start_line":       safe_float(topic_data.get("topic_start_line")),
                "topic_end_line":         safe_float(topic_data.get("topic_end_line")),
                "topic_trans_word_count": safe_float(topic_data.get("topic_trans_word_count")),
                "utterances":             utterances,
            })

        except Exception as e:
            print(f"    ⚠️  Skipping topic '{topic_title[:60]}...': {e}")
            continue

    return topics


# ─────────────────────────────────────────────────────────────
# Parse Utterances
# ─────────────────────────────────────────────────────────────

def _parse_utterances(transcripts: list) -> list[dict]:
    """
    Parse all utterances (speaker turns) within a topic.

    For utterances longer than 400 words:
        sentence-transformers has a 512 token limit.
        Anything longer gets silently truncated during embedding,
        meaning the tail of the utterance is lost.
        We split long utterances into sub-chunks before embedding
        so no content is ever truncated.
        Each sub-chunk gets the same metadata (speaker, timestamp)
        as the original utterance.
    """
    utterances = []

    for entry in transcripts:
        try:
            contents = (entry.get("contents") or "").strip()
            if not contents:
                continue

            word_count = safe_float(entry.get("word_count", 0))

            # Determine sub-chunks for embedding
            if needs_chunking(word_count):
                chunks = chunk_text(contents)
            else:
                chunks = [contents]

            utterances.append({
                "line_id":    safe_float(entry.get("line_id")),
                "speaker":    entry.get("speaker", "unknown"),
                "start_s":    safe_float(entry.get("start_s")),
                "end_s":      safe_float(entry.get("end_s")),
                "contents":   contents,
                "word_count": word_count,
                "cum_wc":     safe_float(entry.get("cum_wc")),
                "chunks":     chunks,
            })

        except Exception as e:
            print(f"      ⚠️  Skipping utterance: {e}")
            continue

    return utterances


# ─────────────────────────────────────────────────────────────
# Build Topic Text for Embedding
# ─────────────────────────────────────────────────────────────

def build_topic_text(topic_title: str, utterances: list[dict]) -> str:
    """
    Concatenate topic title + all utterance contents into one text block.

    This is what gets embedded at the topic level.
    Combining the title with all the dialogue gives the embedding model
    a full picture of what the topic discussion was about,
    enabling broad semantic queries like "summarize the fees discussion"
    to find the right topic even when the exact words don't match.
    """
    parts = [topic_title]
    for u in utterances:
        speaker  = u.get("speaker", "unknown")
        contents = u.get("contents", "")
        parts.append(f"{speaker}: {contents}")
    return "\n".join(parts)
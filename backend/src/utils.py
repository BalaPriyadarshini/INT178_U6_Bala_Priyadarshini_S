"""
utils.py
Shared helper functions used across the entire ingestion pipeline.
"""

import re
from datetime import datetime
from typing import Optional


# ─────────────────────────────────────────────────────────────
# Meeting ID Parsing
# AlamedaCC_01022019  →  city="AlamedaCC", date="2019-01-02"
# ─────────────────────────────────────────────────────────────

def parse_meeting_id(meeting_id: str) -> dict:
    """
    Parse meeting_id string into city and ISO date.

    Handles:
        AlamedaCC_01022019   →  MMDDYYYY
        SomeCity_20190102    →  YYYYMMDD

    Returns:
        {"city": "AlamedaCC", "date": "2019-01-02"}
    """
    result = {"city": meeting_id, "date": None}

    try:
        parts = meeting_id.rsplit("_", 1)
        if len(parts) != 2:
            return result

        city     = parts[0]
        raw_date = parts[1]

        # MMDDYYYY  e.g. 01022019
        if re.fullmatch(r"\d{8}", raw_date):
            mm   = raw_date[0:2]
            dd   = raw_date[2:4]
            yyyy = raw_date[4:8]
            try:
                parsed = datetime.strptime(f"{yyyy}-{mm}-{dd}", "%Y-%m-%d")
                result["city"] = city
                result["date"] = parsed.strftime("%Y-%m-%d")
                return result
            except ValueError:
                pass

        # YYYYMMDD  e.g. 20190102
        if re.fullmatch(r"(19|20)\d{6}", raw_date):
            parsed = datetime.strptime(raw_date, "%Y%m%d")
            result["city"] = city
            result["date"] = parsed.strftime("%Y-%m-%d")

    except Exception:
        pass

    return result


# ─────────────────────────────────────────────────────────────
# Timestamp Conversion
# 2683.07  →  "00:44:43"
# ─────────────────────────────────────────────────────────────

def seconds_to_timestamp(seconds) -> str:
    """Convert float seconds to HH:MM:SS string."""
    try:
        total = int(float(seconds))
        h = total // 3600
        m = (total % 3600) // 60
        s = total % 60
        return f"{h:02d}:{m:02d}:{s:02d}"
    except Exception:
        return "00:00:00"


# ─────────────────────────────────────────────────────────────
# Long Utterance Chunking
# sentence-transformers has a 512-token limit (~400 words)
# ─────────────────────────────────────────────────────────────

MAX_WORDS = 400


def needs_chunking(word_count) -> bool:
    """Return True if utterance exceeds safe embedding length."""
    try:
        return float(word_count or 0) > MAX_WORDS
    except Exception:
        return False


def chunk_text(text: str, chunk_size: int = MAX_WORDS) -> list[str]:
    """
    Split long text into chunks of ~chunk_size words.
    Splits on sentence boundaries where possible.
    Returns original text as single-item list if short enough.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks        = []
    current_words = []

    for word in words:
        current_words.append(word)
        # Split at sentence boundary when near chunk size
        if len(current_words) >= chunk_size and word.endswith((".", "!", "?")):
            chunks.append(" ".join(current_words))
            current_words = []

    # Handle remaining words
    if current_words:
        # Append to last chunk if remainder is small
        if chunks and len(chunks[-1].split()) + len(current_words) <= int(chunk_size * 1.2):
            chunks[-1] += " " + " ".join(current_words)
        else:
            chunks.append(" ".join(current_words))

    return chunks or [text]


# ─────────────────────────────────────────────────────────────
# Safe Type Conversion
# ─────────────────────────────────────────────────────────────

def safe_float(val) -> Optional[float]:
    """Convert value to float safely, return None on failure."""
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None
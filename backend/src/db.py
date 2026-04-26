"""
db.py
SQLite schema definition and all CRUD operations.
Uses SQLAlchemy ORM.
"""

import os
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    create_engine, Column, String, Float, Integer,
    Text, DateTime, ForeignKey, UniqueConstraint, inspect
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session


# ─────────────────────────────────────────────────────────────
# Engine Setup
# ─────────────────────────────────────────────────────────────

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH      = os.path.join(BASE_DIR, "meetings.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base         = declarative_base()


# ─────────────────────────────────────────────────────────────
# Table Definitions
# ─────────────────────────────────────────────────────────────

class Meeting(Base):
    __tablename__ = "meetings"

    meeting_id               = Column(String,  primary_key=True, index=True)
    city                     = Column(String,  nullable=True)
    date                     = Column(String,  nullable=True, index=True)   # YYYY-MM-DD
    meeting_start_s          = Column(Float,   nullable=True)
    meeting_end_s            = Column(Float,   nullable=True)
    meeting_start_line       = Column(Float,   nullable=True)
    meeting_end_line         = Column(Float,   nullable=True)
    meeting_trans_word_count = Column(Float,   nullable=True)
    topic_annotation_source  = Column(String,  nullable=True)
    timestamp_source         = Column(String,  nullable=True)
    uploaded_at              = Column(DateTime, default=datetime.utcnow)


class Topic(Base):
    __tablename__ = "topics"

    id                      = Column(Integer, primary_key=True, autoincrement=True)
    meeting_id              = Column(String,  ForeignKey("meetings.meeting_id"), index=True)
    topic_title             = Column(Text,    nullable=False)
    topic_start_s           = Column(Float,   nullable=True)
    topic_end_s             = Column(Float,   nullable=True)
    topic_start_line        = Column(Float,   nullable=True)
    topic_end_line          = Column(Float,   nullable=True)
    topic_trans_word_count  = Column(Float,   nullable=True)

    __table_args__ = (
        UniqueConstraint("meeting_id", "topic_title", name="uq_meeting_topic"),
    )


class Utterance(Base):
    __tablename__ = "utterances"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    meeting_id = Column(String,  ForeignKey("meetings.meeting_id"), index=True)
    topic_id   = Column(Integer, ForeignKey("topics.id"),           index=True)
    line_id    = Column(Float,   nullable=True)
    speaker    = Column(String,  nullable=True, index=True)
    start_s    = Column(Float,   nullable=True)
    end_s      = Column(Float,   nullable=True)
    contents   = Column(Text,    nullable=False)
    word_count = Column(Float,   nullable=True)
    cum_wc     = Column(Float,   nullable=True)


class SpeakerMap(Base):
    __tablename__ = "speaker_map"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    meeting_id = Column(String,  ForeignKey("meetings.meeting_id"), index=True)
    speaker_id = Column(String,  nullable=False)
    real_name  = Column(String,  nullable=True)

    __table_args__ = (
        UniqueConstraint("meeting_id", "speaker_id", name="uq_meeting_speaker"),
    )


# ─────────────────────────────────────────────────────────────
# Table Creation
# ─────────────────────────────────────────────────────────────

def create_tables():
    """Create all tables if they don't already exist."""
    Base.metadata.create_all(bind=engine)


def tables_exist() -> bool:
    """Check if tables have been created."""
    return "meetings" in inspect(engine).get_table_names()


# ─────────────────────────────────────────────────────────────
# Insert Operations
# ─────────────────────────────────────────────────────────────

def insert_meeting(session: Session, data: dict):
    """Insert one meeting. Skips silently if already exists."""
    if session.get(Meeting, data["meeting_id"]):
        return
    session.add(Meeting(**data))


def insert_topic(session: Session, data: dict) -> int:
    """
    Insert one topic. Returns topic id.
    Returns existing id if duplicate (meeting_id + topic_title).
    """
    existing = (
        session.query(Topic)
        .filter_by(meeting_id=data["meeting_id"], topic_title=data["topic_title"])
        .first()
    )
    if existing:
        return existing.id

    topic = Topic(**data)
    session.add(topic)
    session.flush()   # get auto-generated id immediately
    return topic.id


def bulk_insert_utterances(session: Session, rows: list[dict]):
    """Batch insert utterances for performance."""
    if rows:
        session.bulk_insert_mappings(Utterance, rows)


# ─────────────────────────────────────────────────────────────
# Read Operations
# ─────────────────────────────────────────────────────────────

def get_all_meetings(session: Session) -> list[dict]:
    """Return all meetings ordered by date."""
    rows = session.query(Meeting).order_by(Meeting.date).all()
    return [
        {
            "meeting_id": r.meeting_id,
            "city":       r.city,
            "date":       r.date,
            "word_count": r.meeting_trans_word_count,
        }
        for r in rows
    ]


def get_meeting_by_id(session: Session, meeting_id: str) -> Optional[dict]:
    """Return single meeting metadata dict."""
    r = session.get(Meeting, meeting_id)
    if not r:
        return None
    return {
        "meeting_id": r.meeting_id,
        "city":       r.city,
        "date":       r.date,
        "start_s":    r.meeting_start_s,
        "end_s":      r.meeting_end_s,
        "word_count": r.meeting_trans_word_count,
    }


def get_topics_for_meeting(session: Session, meeting_id: str) -> list[dict]:
    """Return all topics for a meeting, ordered by start time."""
    rows = (
        session.query(Topic)
        .filter_by(meeting_id=meeting_id)
        .order_by(Topic.topic_start_s)
        .all()
    )
    return [
        {
            "id":          r.id,
            "meeting_id":  r.meeting_id,
            "topic_title": r.topic_title,
            "start_s":     r.topic_start_s,
            "end_s":       r.topic_end_s,
            "word_count":  r.topic_trans_word_count,
        }
        for r in rows
    ]


def get_utterances(
    session:    Session,
    meeting_id: Optional[str] = None,
    topic_id:   Optional[int] = None,
    speaker:    Optional[str] = None,
    date:       Optional[str] = None,
) -> list[dict]:
    """
    Flexible utterance fetch with optional filters.
    Joins meetings table when date filter is needed.
    """
    query = session.query(Utterance)

    if date:
        query = (
            query.join(Meeting, Meeting.meeting_id == Utterance.meeting_id)
                 .filter(Meeting.date == date)
        )
    if meeting_id:
        query = query.filter(Utterance.meeting_id == meeting_id)
    if topic_id:
        query = query.filter(Utterance.topic_id == topic_id)
    if speaker:
        query = query.filter(Utterance.speaker == speaker)

    rows = query.order_by(Utterance.start_s).all()

    return [
        {
            "id":         r.id,
            "meeting_id": r.meeting_id,
            "topic_id":   r.topic_id,
            "line_id":    r.line_id,
            "speaker":    r.speaker,
            "start_s":    r.start_s,
            "end_s":      r.end_s,
            "contents":   r.contents,
            "word_count": r.word_count,
        }
        for r in rows
    ]


def get_meetings_by_date(session: Session, date: str) -> list[dict]:
    """Return all meetings on a specific date."""
    rows = session.query(Meeting).filter_by(date=date).all()
    return [
        {"meeting_id": r.meeting_id, "city": r.city, "date": r.date}
        for r in rows
    ]


def get_distinct_speakers(session: Session, meeting_id: str) -> list[str]:
    """Return sorted list of unique speaker IDs in a meeting."""
    rows = (
        session.query(Utterance.speaker)
        .filter_by(meeting_id=meeting_id)
        .distinct()
        .all()
    )
    return sorted([r[0] for r in rows if r[0]])


# ─────────────────────────────────────────────────────────────
# Speaker Map Operations
# ─────────────────────────────────────────────────────────────

def upsert_speaker_map(session: Session, meeting_id: str, speaker_id: str, real_name: str):
    """Insert or update a speaker name mapping."""
    existing = (
        session.query(SpeakerMap)
        .filter_by(meeting_id=meeting_id, speaker_id=speaker_id)
        .first()
    )
    if existing:
        existing.real_name = real_name
    else:
        session.add(SpeakerMap(
            meeting_id=meeting_id,
            speaker_id=speaker_id,
            real_name=real_name
        ))
    session.commit()


def get_speaker_map(session: Session, meeting_id: str) -> dict:
    """Return {speaker_id: real_name} dict for a meeting."""
    rows = session.query(SpeakerMap).filter_by(meeting_id=meeting_id).all()
    return {r.speaker_id: r.real_name for r in rows if r.real_name}

def resolve_speaker(session: Session, meeting_id: str, speaker_id: str) -> str:
    """Return real name for a speaker if mapped, otherwise the raw ID."""
    row = (
        session.query(SpeakerMap)
        .filter_by(meeting_id=meeting_id, speaker_id=speaker_id)
        .first()
    )
    return row.real_name if (row and row.real_name) else speaker_id

# ─────────────────────────────────────────────────────────────
# Ingestion Status
# ─────────────────────────────────────────────────────────────

def is_already_ingested(session: Session) -> bool:
    """Check if data has already been loaded."""
    try:
        return session.query(Meeting).count() > 0
    except Exception:
        return False


def get_ingestion_stats(session: Session) -> dict:
    """Return row counts for all tables."""
    return {
        "meetings":   session.query(Meeting).count(),
        "topics":     session.query(Topic).count(),
        "utterances": session.query(Utterance).count(),
    }
"""
main.py
FastAPI backend for Meeting Notes Summarizer.
Exposes all query and data endpoints consumed by the HTML frontend.
"""

import os
import sys
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# Make src importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

app = FastAPI(title="Meeting Notes Summarizer API", version="1.0.0")

# Allow frontend to call backend (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question:   str
    mode:       str = "single"       # "single" | "cross"
    meeting_id: Optional[str] = None


class SpeakerMapRequest(BaseModel):
    meeting_id: str
    speaker_id: str
    real_name:  str


# ─────────────────────────────────────────────────────────────
# Health Check
# ─────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    """Check backend status and DB connectivity."""
    try:
        from src.db import SessionLocal, get_ingestion_stats, create_tables
        from src.llm import PRIMARY_MODEL

        create_tables()
        with SessionLocal() as session:
            stats = get_ingestion_stats(session)

        api_key_ok = bool(os.getenv("GROQ_API_KEY", "").strip())

        return {
            "status":        "ok",
            "model":         PRIMARY_MODEL,
            "api_key_loaded": api_key_ok,
            "meetings":      stats.get("meetings", 0),
            "topics":        stats.get("topics", 0),
            "utterances":    stats.get("utterances", 0),
        }
    except Exception as e:
        return {"status": "error", "detail": str(e)}


# ─────────────────────────────────────────────────────────────
# Meetings
# ─────────────────────────────────────────────────────────────

@app.get("/api/meetings")
def list_meetings():
    """Return all meetings ordered by date."""
    try:
        from src.db import SessionLocal, get_all_meetings
        with SessionLocal() as session:
            return get_all_meetings(session)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/meetings/{meeting_id}")
def get_meeting(meeting_id: str):
    """Return meeting metadata + all topics."""
    try:
        from src.db import SessionLocal, get_meeting_by_id, get_topics_for_meeting
        from src.utils import seconds_to_timestamp

        with SessionLocal() as session:
            mtg    = get_meeting_by_id(session, meeting_id)
            topics = get_topics_for_meeting(session, meeting_id)

        if not mtg:
            raise HTTPException(status_code=404, detail=f"Meeting {meeting_id} not found")

        # Add formatted timestamps to topics
        for t in topics:
            t["start_ts"] = seconds_to_timestamp(t.get("start_s") or 0)
            t["end_ts"]   = seconds_to_timestamp(t.get("end_s") or 0)

        mtg["topics"] = topics
        return mtg

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# Speakers
# ─────────────────────────────────────────────────────────────

@app.get("/api/speakers/{meeting_id}")
def get_speakers(meeting_id: str):
    """Return distinct speakers and their name mappings for a meeting."""
    try:
        from src.db import SessionLocal, get_distinct_speakers, get_speaker_map

        with SessionLocal() as session:
            speakers = get_distinct_speakers(session, meeting_id)
            spk_map  = get_speaker_map(session, meeting_id)

        return {"speakers": speakers, "map": spk_map}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/speaker-map")
def save_speaker_map(req: SpeakerMapRequest):
    """Save or update a speaker name mapping."""
    try:
        from src.db import SessionLocal, upsert_speaker_map

        with SessionLocal() as session:
            upsert_speaker_map(
                session,
                req.meeting_id,
                req.speaker_id,
                req.real_name
            )
        return {"success": True}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# Query
# ─────────────────────────────────────────────────────────────

@app.post("/api/query")
def query(req: QueryRequest):
    """
    Main query endpoint.
    Runs the LangChain agent and returns answer + citations.
    """
    if not os.getenv("GROQ_API_KEY", "").strip():
        raise HTTPException(
            status_code=401,
            detail="GROQ_API_KEY not set. Add it to your .env file."
        )

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        from src.agent import run_query

        result = run_query(
            question=req.question,
            mode=req.mode,
            selected_meeting_id=req.meeting_id if req.mode == "single" else None,
        )
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# Serve Frontend
# ─────────────────────────────────────────────────────────────

# Serve static frontend files
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")

if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
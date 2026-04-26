"""
vector_store.py
ChromaDB setup, embedding, and semantic search operations.
Two collections: topics_index and utterances_index.
"""

import os
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_store")

TOPICS_COLLECTION     = "topics_index"
UTTERANCES_COLLECTION = "utterances_index"
EMBEDDING_MODEL       = "all-MiniLM-L6-v2"
EMBED_BATCH_SIZE      = 64


# ─────────────────────────────────────────────────────────────
# Singletons
# ─────────────────────────────────────────────────────────────

_client         = None
_model          = None
_topics_col     = None
_utterances_col = None


def _get_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        os.makedirs(CHROMA_DIR, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
    return _client


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"  📦 Loading embedding model ({EMBEDDING_MODEL})...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"  ✅ Embedding model loaded.")
    return _model


def _topics() -> chromadb.Collection:
    global _topics_col
    if _topics_col is None:
        _topics_col = _get_client().get_or_create_collection(
            name=TOPICS_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
    return _topics_col


def _utterances() -> chromadb.Collection:
    global _utterances_col
    if _utterances_col is None:
        _utterances_col = _get_client().get_or_create_collection(
            name=UTTERANCES_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
    return _utterances_col


# ─────────────────────────────────────────────────────────────
# Initialise
# ─────────────────────────────────────────────────────────────

def init_collections():
    """Create both ChromaDB collections if they don't exist."""
    _topics()
    _utterances()


def is_already_embedded() -> bool:
    """True if topics collection already has documents."""
    try:
        return _topics().count() > 0
    except Exception:
        return False


def get_stats() -> dict:
    """Return document counts for both collections."""
    return {
        "topics":     _topics().count(),
        "utterances": _utterances().count(),
    }


# ─────────────────────────────────────────────────────────────
# Batch Embed and Store — Topics
# ─────────────────────────────────────────────────────────────

def embed_topics_batch(batch: list[dict]):
    """
    Embed and upsert a batch of topic documents into topics_index.

    Each item in batch:
    {
        "id":          str,    # unique chroma doc id
        "text":        str,    # topic_title + all utterances concatenated
        "meeting_id":  str,
        "topic_id":    int,
        "topic_title": str,
        "date":        str,
        "city":        str,
        "start_s":     float,
        "end_s":       float,
    }

    Why topic-level embeddings:
        Used for broad semantic queries:
        "summarize the transport fees discussion"
        "which meetings talked about road construction"
        The full topic text gives the model enough context to match
        even when the user's phrasing doesn't match the formal title.
    """
    if not batch:
        return

    model = _get_model()
    col   = _topics()

    texts     = [item["text"] for item in batch]
    ids       = [item["id"]   for item in batch]
    metadatas = [
        {
            "meeting_id":  item["meeting_id"],
            "topic_id":    str(item.get("topic_id", "")),
            "topic_title": item["topic_title"][:500],   # ChromaDB metadata value limit
            "date":        str(item.get("date") or ""),
            "city":        str(item.get("city") or ""),
            "start_s":     str(item.get("start_s") or ""),
            "end_s":       str(item.get("end_s") or ""),
        }
        for item in batch
    ]

    embeddings = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=False
    ).tolist()

    col.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


# ─────────────────────────────────────────────────────────────
# Batch Embed and Store — Utterances
# ─────────────────────────────────────────────────────────────

def embed_utterances_batch(batch: list[dict]):
    """
    Embed and upsert a batch of utterance documents into utterances_index.

    Each item in batch:
    {
        "id":          str,    # unique chroma doc id
        "text":        str,    # contents (or sub-chunk of contents)
        "meeting_id":  str,
        "topic_id":    int,
        "topic_title": str,
        "speaker":     str,
        "date":        str,
        "start_s":     float,
        "end_s":       float,
        "line_id":     float,
    }

    Why utterance-level embeddings:
        Used for specific queries:
        "what did speaker_3 say"
        "find where ambulance costs were mentioned"
        Each speaker turn is a precise retrievable unit.
        Long utterances are pre-split into sub-chunks
        so no content is truncated by the 512-token model limit.
    """
    if not batch:
        return

    model = _get_model()
    col   = _utterances()

    texts     = [item["text"] for item in batch]
    ids       = [item["id"]   for item in batch]
    metadatas = [
        {
            "meeting_id":  item["meeting_id"],
            "topic_id":    str(item.get("topic_id", "")),
            "topic_title": str(item.get("topic_title", ""))[:300],
            "speaker":     str(item.get("speaker") or ""),
            "date":        str(item.get("date") or ""),
            "start_s":     str(item.get("start_s") or ""),
            "end_s":       str(item.get("end_s") or ""),
            "line_id":     str(item.get("line_id") or ""),
        }
        for item in batch
    ]

    embeddings = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=False
    ).tolist()

    col.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


# ─────────────────────────────────────────────────────────────
# Query — Topics
# ─────────────────────────────────────────────────────────────

def query_topics(
    query_text: str,
    n_results:  int = 5,
    meeting_id: Optional[str] = None,
    date:       Optional[str] = None,
) -> list[dict]:
    """
    Semantic search over topics_index.
    Optional filters: meeting_id, date.
    Returns list of result dicts with text, metadata, score.
    """
    col   = _topics()
    model = _get_model()

    if col.count() == 0:
        return []

    embedding = model.encode([query_text]).tolist()
    where     = _build_where(meeting_id=meeting_id, date=date)

    kwargs = dict(
        query_embeddings=embedding,
        n_results=min(n_results, col.count()),
        include=["documents", "metadatas", "distances"]
    )
    if where:
        kwargs["where"] = where

    return _format(col.query(**kwargs))


# ─────────────────────────────────────────────────────────────
# Query — Utterances
# ─────────────────────────────────────────────────────────────

def query_utterances(
    query_text: str,
    n_results:  int = 10,
    meeting_id: Optional[str] = None,
    date:       Optional[str] = None,
    speaker:    Optional[str] = None,
    topic_id:   Optional[int] = None,
) -> list[dict]:
    """
    Semantic search over utterances_index.
    Optional filters: meeting_id, date, speaker, topic_id.
    """
    col   = _utterances()
    model = _get_model()

    if col.count() == 0:
        return []

    embedding = model.encode([query_text]).tolist()
    where     = _build_where(
        meeting_id=meeting_id,
        date=date,
        speaker=speaker,
        topic_id=topic_id
    )

    kwargs = dict(
        query_embeddings=embedding,
        n_results=min(n_results, col.count()),
        include=["documents", "metadatas", "distances"]
    )
    if where:
        kwargs["where"] = where

    return _format(col.query(**kwargs))


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _build_where(
    meeting_id: Optional[str] = None,
    date:       Optional[str] = None,
    speaker:    Optional[str] = None,
    topic_id:   Optional[int] = None,
) -> Optional[dict]:
    """
    Build ChromaDB where-filter dict.
    Multiple conditions use $and operator.
    """
    conditions = []

    if meeting_id:
        conditions.append({"meeting_id": {"$eq": meeting_id}})
    if date:
        conditions.append({"date": {"$eq": date}})
    if speaker:
        conditions.append({"speaker": {"$eq": speaker}})
    if topic_id is not None:
        conditions.append({"topic_id": {"$eq": str(topic_id)}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _format(results: dict) -> list[dict]:
    """Flatten raw ChromaDB query results into a clean list of dicts."""
    output = []
    if not results or not results.get("ids"):
        return output

    ids       = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for i, doc_id in enumerate(ids):
        output.append({
            "id":       doc_id,
            "text":     documents[i],
            "metadata": metadatas[i],
            "score":    round(1 - distances[i], 4),   # cosine similarity 0–1
        })

    return output
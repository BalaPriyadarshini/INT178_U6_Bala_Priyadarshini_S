"""
prompts.py
LangChain PromptTemplate definitions for each query intent.

"""

from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate


# ─────────────────────────────────────────────────────────────
# Shared System Instruction (base for all prompts)
# ─────────────────────────────────────────────────────────────

BASE_SYSTEM = """You are an expert meeting analyst assistant.
You have been given excerpts from real city council meeting transcripts.

STRICT RULES — follow these exactly:
1. Answer ONLY from the transcript excerpts provided below. Never use outside knowledge.
2. ALWAYS cite your sources for every claim:
   include Speaker, Timestamp, Topic, and Meeting ID.
3. If the answer is not found in the provided excerpts, say exactly:
   "This information was not found in the provided transcript excerpts."
4. Do not pad, repeat, or speculate beyond what the transcript says.
5. Be clear and structured. Use sections if covering multiple points.
6. If a speaker has a real name in the context, use it. Otherwise use the speaker ID.
"""


# ─────────────────────────────────────────────────────────────
# Intent: Summarize
# ─────────────────────────────────────────────────────────────

SUMMARIZE_SYSTEM = BASE_SYSTEM + """
TASK: Provide a structured summary of the meeting or topic discussed.

FORMAT:
## Overview
(2-3 sentence high-level summary)

## Topics Discussed
(Each topic with key points — cite speaker and timestamp)

## Key Outcomes
(What was concluded or agreed upon)
"""

SUMMARIZE_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(SUMMARIZE_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        "TRANSCRIPT EXCERPTS:\n{context}\n\n---\n\nQUESTION: {question}"
    )
])


# ─────────────────────────────────────────────────────────────
# Intent: Action Items
# ─────────────────────────────────────────────────────────────

ACTION_ITEMS_SYSTEM = BASE_SYSTEM + """
TASK: Extract all action items, tasks, and responsibilities from the transcript.

FORMAT:
## Action Items

For each action item:
**Task:** [what needs to be done]
**Owner:** [who is responsible]
**Deadline:** [if mentioned, else "Not specified"]
**Source:** Meeting | Topic | Speaker | Timestamp

If no explicit action items exist, mention any implied next steps.
"""

ACTION_ITEMS_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(ACTION_ITEMS_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        "TRANSCRIPT EXCERPTS:\n{context}\n\n---\n\nQUESTION: {question}"
    )
])


# ─────────────────────────────────────────────────────────────
# Intent: Decisions
# ─────────────────────────────────────────────────────────────

DECISIONS_SYSTEM = BASE_SYSTEM + """
TASK: Extract all decisions, votes, resolutions, and conclusions.

FORMAT:
## Decisions Made

For each decision:
**Decision:** [what was decided]
**How:** [unanimous vote / motion / consensus / etc.]
**Who:** [speakers involved]
**Source:** Meeting | Topic | Timestamp

If no formal decisions were made, note any directions or agreements given.
"""

DECISIONS_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(DECISIONS_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        "TRANSCRIPT EXCERPTS:\n{context}\n\n---\n\nQUESTION: {question}"
    )
])


# ─────────────────────────────────────────────────────────────
# Intent: Follow-up Items
# ─────────────────────────────────────────────────────────────

FOLLOWUP_SYSTEM = BASE_SYSTEM + """
TASK: Extract all follow-up items, open questions, pending items, and unresolved discussions.

FORMAT:
## Follow-up Items & Open Questions

For each item:
**Item:** [description]
**Status:** [pending / deferred / to be scheduled / etc.]
**Raised By:** [speaker]
**Source:** Meeting | Topic | Timestamp
"""

FOLLOWUP_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(FOLLOWUP_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        "TRANSCRIPT EXCERPTS:\n{context}\n\n---\n\nQUESTION: {question}"
    )
])


# ─────────────────────────────────────────────────────────────
# Intent: Speaker Query
# ─────────────────────────────────────────────────────────────

SPEAKER_SYSTEM = BASE_SYSTEM + """
TASK: Summarize everything the specified speaker said in the provided excerpts.

FORMAT:
## Speaker Summary

**Speaker:** [name or ID]
**Meeting:** [meeting details]

Chronologically, for each statement:
- [Timestamp] [Topic]: [what was said — cite exactly from transcript]

Cover every statement the speaker made. Do not skip any.
"""

SPEAKER_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(SPEAKER_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        "TRANSCRIPT EXCERPTS:\n{context}\n\n---\n\nQUESTION: {question}"
    )
])


# ─────────────────────────────────────────────────────────────
# Intent: Cross-Meeting
# ─────────────────────────────────────────────────────────────

CROSS_MEETING_SYSTEM = BASE_SYSTEM + """
TASK: Answer the question by drawing from multiple meeting transcripts.

FORMAT:
## Cross-Meeting Analysis

Group findings by meeting:

### [Meeting ID] — [Date]
(findings with speaker + timestamp citations)

### [Meeting ID] — [Date]
(findings)

## Overall Summary
(synthesize findings across all meetings)
"""

CROSS_MEETING_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(CROSS_MEETING_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        "TRANSCRIPT EXCERPTS:\n{context}\n\n---\n\nQUESTION: {question}"
    )
])


# ─────────────────────────────────────────────────────────────
# Intent: General
# ─────────────────────────────────────────────────────────────

GENERAL_SYSTEM = BASE_SYSTEM + """
TASK: Answer the question directly based on the transcript excerpts provided.

Be specific. Cite speaker, timestamp, and topic for every factual claim.
If multiple meetings are relevant, group your answer by meeting.
"""

GENERAL_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(GENERAL_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        "TRANSCRIPT EXCERPTS:\n{context}\n\n---\n\nQUESTION: {question}"
    )
])


# ─────────────────────────────────────────────────────────────
# Intent → Prompt Router
# ─────────────────────────────────────────────────────────────

PROMPT_MAP = {
    "summarize":    SUMMARIZE_PROMPT,
    "action_items": ACTION_ITEMS_PROMPT,
    "decisions":    DECISIONS_PROMPT,
    "followup":     FOLLOWUP_PROMPT,
    "speaker":      SPEAKER_PROMPT,
    "cross":        CROSS_MEETING_PROMPT,
    "general":      GENERAL_PROMPT,
}


def get_prompt(intent: str) -> ChatPromptTemplate:
    """Return the appropriate prompt template for a given intent."""
    return PROMPT_MAP.get(intent, GENERAL_PROMPT)


# ─────────────────────────────────────────────────────────────
# Context Block Builders
# ─────────────────────────────────────────────────────────────

def build_context_from_chroma(results: list[dict], speaker_map: dict = None) -> str:
    """
    Format ChromaDB retrieved results into a readable context block
    that gets injected into the prompt {context} variable.
    """
    if not results:
        return "No relevant transcript excerpts found."

    from  src.utils import seconds_to_timestamp

    lines = []
    for r in results:
        meta    = r.get("metadata", {})
        text    = r.get("text", "")

        meeting_id  = meta.get("meeting_id", "")
        date        = meta.get("date", "")
        topic_title = meta.get("topic_title", "")
        speaker     = meta.get("speaker", "")
        start_s     = meta.get("start_s", "")
        end_s       = meta.get("end_s", "")

        # Resolve real name if available
        display_speaker = speaker
        if speaker_map and meeting_id in speaker_map:
            display_speaker = speaker_map[meeting_id].get(speaker, speaker)

        # Format timestamps
        try:
            ts = (
                f"{seconds_to_timestamp(float(start_s))} – "
                f"{seconds_to_timestamp(float(end_s))}"
            ) if start_s else ""
        except Exception:
            ts = ""

        lines.append(
            f"---\n"
            f"Meeting: {meeting_id}  |  Date: {date}\n"
            f"Topic: {topic_title}\n"
            f"Speaker: {display_speaker}  |  Time: {ts}\n\n"
            f"{text}\n"
        )

    return "\n".join(lines)


def build_context_from_sql(
    utterances:  list[dict],
    topic_map:   dict = None,
    speaker_map: dict = None
) -> str:
    """
    Format SQLite utterance rows into a readable context block.
    Used when exact structured filters (date/speaker/meeting) are applied.
    """
    if not utterances:
        return "No transcript data found for the specified filters."

    from  src.utils import seconds_to_timestamp

    lines = []
    for u in utterances:
        meeting_id = u.get("meeting_id", "")
        topic_id   = u.get("topic_id")
        speaker    = u.get("speaker", "")
        start_s    = u.get("start_s")
        end_s      = u.get("end_s")
        contents   = u.get("contents", "")

        topic_title = "Unknown Topic"
        if topic_map and topic_id in topic_map:
            topic_title = topic_map[topic_id]

        display_speaker = speaker
        if speaker_map and meeting_id in speaker_map:
            display_speaker = speaker_map[meeting_id].get(speaker, speaker)

        ts = (
            f"{seconds_to_timestamp(start_s)} – "
            f"{seconds_to_timestamp(end_s)}"
        ) if start_s else ""

        lines.append(
            f"---\n"
            f"Meeting: {meeting_id}\n"
            f"Topic: {topic_title}\n"
            f"Speaker: {display_speaker}  |  Time: {ts}\n\n"
            f"{contents}\n"
        )

    return "\n".join(lines)
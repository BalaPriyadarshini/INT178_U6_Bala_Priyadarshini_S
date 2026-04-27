"""
agent.py
LangChain Agent that orchestrates tools, prompts, and LLM.

"""

import re
from typing import Optional

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import HumanMessage, SystemMessage

from  src.llm import get_primary_llm, get_fallback_llm, PRIMARY_MODEL, FALLBACK_MODEL
from  src.tools import ALL_TOOLS
from  src.db import SessionLocal


# ─────────────────────────────────────────────────────────────
# Intent Detection
# ─────────────────────────────────────────────────────────────

INTENT_KEYWORDS = {
    "summarize":    ["summarize", "summary", "overview", "recap",
                     "brief", "what happened", "tell me about"],
    "action_items": ["action item", "action items", "task", "tasks",
                     "todo", "assigned", "responsible", "who will", "who should"],
    "decisions":    ["decision", "decisions", "decided", "voted",
                     "approved", "resolution", "passed", "concluded"],
    "followup":     ["follow up", "follow-up", "pending", "open question",
                     "unresolved", "next step", "outstanding"],
    "speaker":      ["what did", "speaker said", "spoke", "said by",
                     "mentioned by", "what did speaker"],
}

SPEAKER_RE = re.compile(r"speaker[_\s]?(\d+)", re.IGNORECASE)

MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "may": "05", "jun": "06", "jul": "07", "aug": "08",
    "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    "january": "01", "february": "02", "march": "03", "april": "04",
    "june": "06", "july": "07", "august": "08", "september": "09",
    "october": "10", "november": "11", "december": "12",
}


def detect_intent(question: str) -> str:
    q = question.lower()
    for intent, keywords in INTENT_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return intent
    return "general"


def extract_speaker(question: str) -> Optional[str]:
    m = SPEAKER_RE.search(question)
    return f"speaker_{m.group(1)}" if m else None


def extract_date(question: str) -> Optional[str]:
    q = question

    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", q)
    if m:
        return m.group(0)

    m = re.search(
        r"\b(january|february|march|april|may|june|july|august|"
        r"september|october|november|december|"
        r"jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)"
        r"[\s.]+(\d{1,2}),?\s*(\d{4})\b",
        q, re.IGNORECASE
    )
    if m:
        month = MONTH_MAP.get(m.group(1).lower())
        day   = m.group(2).zfill(2)
        year  = m.group(3)
        if month:
            return f"{year}-{month}-{day}"

    m = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", q)
    if m:
        return f"{m.group(3)}-{m.group(1).zfill(2)}-{m.group(2).zfill(2)}"

    return None


# ─────────────────────────────────────────────────────────────
# Prompt Templates
# ─────────────────────────────────────────────────────────────

SUMMARIZE_SYSTEM = """You are a meeting analyst. Given transcript excerpts from a city council meeting,
write a concise summary paragraph (4–6 sentences) covering the main topics discussed, key points raised,
and any notable outcomes. Do not use bullet points or headers — write in flowing prose only."""

SPEAKER_SYSTEM = """You are a meeting analyst. Given transcript excerpts, summarize what the specified
speaker said. Group related points together. Be concise — 3–5 sentences."""

GENERAL_SYSTEM = """You are a meeting analyst with access to city council meeting transcripts.
Answer the user's question using only the provided transcript excerpts. Be factual and concise.
Always cite the meeting ID and speaker when referencing specific statements."""

ACTION_SYSTEM = """You are a meeting analyst. From the transcript excerpts, extract all action items
and tasks that were assigned or discussed. For each, state: who is responsible, what the task is,
and any deadline mentioned. If none are found, say so clearly."""

DECISIONS_SYSTEM = """You are a meeting analyst. From the transcript excerpts, extract all decisions,
votes, approvals, or resolutions that were made. Be concise and factual."""

FOLLOWUP_SYSTEM = """You are a meeting analyst. From the transcript excerpts, identify all open questions,
pending items, follow-up actions, and unresolved matters discussed. Be concise."""

INTENT_SYSTEM_MAP = {
    "summarize":    SUMMARIZE_SYSTEM,
    "speaker":      SPEAKER_SYSTEM,
    "action_items": ACTION_SYSTEM,
    "decisions":    DECISIONS_SYSTEM,
    "followup":     FOLLOWUP_SYSTEM,
    "general":      GENERAL_SYSTEM,
}


# ─────────────────────────────────────────────────────────────
# Agent System Prompt
# ─────────────────────────────────────────────────────────────

AGENT_SYSTEM = """You are a meeting transcript analyst with access to a database
of city council meeting transcripts.

TOOL SELECTION RULES (follow strictly):
1. Speaker only ("what did speaker_0 say?")
   → semantic_search with speaker filter + a broad query like "discussion comments remarks"
     DO NOT use search_by_speaker alone — it can return too much data.

2. Speaker + topic ("what did speaker_0 say about fees?")
   → semantic_search with both speaker and query set to the topic keyword.

3. Speaker + date ("what did speaker_0 say on 2019-01-02?")
   → search_by_date with date and speaker, then semantic_search for detail.

4. Date only → search_by_date

5. Topic/theme only → semantic_search

6. Summarize a meeting → get_meeting_topics first, then semantic_search (n_results=8) for content

7. Cross-meeting / global:
- user explicitly says "across meetings", "overall", "compare meetings"
→ THEN use search_cross_meeting

8. Need a meeting_id → list_all_meetings

CRITICAL TOOL CALL RULES:
- NEVER include "speaker" field unless explicitly required
- NEVER pass speaker=null or speaker=""
- If speaker is not specified in the user query → DO NOT include the speaker parameter at all
- For topic queries → ONLY pass "query" and "n_results"

IMPORTANT:
- Use SHORT keyword queries (not full long titles)
- Always pass meeting_id when one is specified in the [Selected meeting:] hint.
- Never call search_by_speaker without also setting n_results ≤ 10.
- After collecting tool results, synthesize a clear answer.
- Always include Meeting ID, Speaker, and Timestamp in citations.
- If nothing is found, say so explicitly.
"""


# ─────────────────────────────────────────────────────────────
# Build Agent
# ─────────────────────────────────────────────────────────────

def build_agent(use_fallback: bool = False) -> AgentExecutor:
    llm = get_fallback_llm() if use_fallback else get_primary_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", AGENT_SYSTEM),
        ("human",  "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(
        llm=llm,
        tools=ALL_TOOLS,
        prompt=prompt,
    )

    return AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=False,
        max_iterations=6,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )


# ─────────────────────────────────────────────────────────────
# Main Query Function
# ─────────────────────────────────────────────────────────────

def run_query(
    question:            str,
    mode:                str = "single",
    selected_meeting_id: Optional[str] = None,
) -> dict:

    intent  = detect_intent(question)
    speaker = extract_speaker(question)
    date    = extract_date(question)

    meeting_id = selected_meeting_id if mode == "single" else None

    # Build enriched question for the agent
    enriched_parts = [question]

    if meeting_id:
        enriched_parts.append(f"[Selected meeting: {meeting_id}]")
    if date:
        enriched_parts.append(f"[Date filter: {date}]")
    if speaker:
        enriched_parts.append(
            f"[Speaker filter: {speaker}] "
            f"(IMPORTANT: use semantic_search with speaker='{speaker}' and n_results=10 "
            f"rather than search_by_speaker to avoid token overflow)"
        )
    if mode == "cross":
        enriched_parts.append("[Search across ALL meetings — do not restrict to one meeting]")
    if intent == "summarize":
        enriched_parts.append(
            "[Intent: summarize] Call get_meeting_topics first, "
            "then semantic_search with n_results=8 to gather content."
        )

    enriched_question = "\n".join(enriched_parts)

    # Run agent
    model_used = PRIMARY_MODEL
    try:
        executor = build_agent(use_fallback=False)
        result   = executor.invoke({"input": enriched_question})
    except Exception as e:
        err = str(e).lower()
        if "rate" in err or "429" in err or "token" in err or "limit" in err:
            model_used = FALLBACK_MODEL
            executor   = build_agent(use_fallback=True)
            result     = executor.invoke({"input": enriched_question})
        else:
            raise

    # Extract tool outputs as context
    intermediate = result.get("intermediate_steps", [])
    context_blocks = []
    tools_used = []

    for step in intermediate:
        if len(step) >= 2:
            context_blocks.append(str(step[1]))
        if hasattr(step[0], "tool"):
            tools_used.append(step[0].tool)

    context = "\n\n".join(context_blocks).strip()
    if not context:
        context = "No relevant transcript excerpts found."

    # Cap context to ~6000 chars to stay within token budget
    if len(context) > 6000:
        context = context[:6000] + "\n…[truncated for length]"

    # Final answer via intent-specific prompt
    system_msg = INTENT_SYSTEM_MAP.get(intent, GENERAL_SYSTEM)
    llm = get_primary_llm() if model_used == PRIMARY_MODEL else get_fallback_llm()

    try:
        messages = [
            SystemMessage(content=system_msg),
            HumanMessage(content=f"Transcript excerpts:\n{context}\n\nQuestion: {question}"),
        ]
        response = llm.invoke(messages)
        answer   = response.content
    except Exception as e:
        answer = f"Error generating answer: {e}"

    citations = _extract_citations(intermediate)

    return {
        "answer":     answer,
        "intent":     intent,
        "citations":  citations,
        "tools_used": list(set(tools_used)),
        "model":      model_used,
    }


# ─────────────────────────────────────────────────────────────
# Citation Extraction
# ─────────────────────────────────────────────────────────────

def _extract_citations(intermediate_steps: list) -> list[dict]:
    citations = []
    seen      = set()

    citation_re = re.compile(
        r"\[Meeting:\s*(?P<meeting>[^\|]+)\|"
        r"\s*(?:Date:\s*(?P<date>[^\|]+)\|)?"
        r"\s*Topic:\s*(?P<topic>[^\|]+)\|"
        r"\s*Speaker:\s*(?P<speaker>[^\|]+)\|"
        r"\s*Time:\s*(?P<time>[^\]]+)\]"
    )

    for step in intermediate_steps:
        if len(step) < 2:
            continue
        tool_output = str(step[1])

        for m in citation_re.finditer(tool_output):
            key = (
                m.group("meeting").strip(),
                m.group("speaker").strip(),
                m.group("time").strip(),
            )
            if key in seen:
                continue
            seen.add(key)

            citations.append({
                "meeting_id": m.group("meeting").strip(),
                "date":       (m.group("date") or "").strip(),
                "topic":      m.group("topic").strip(),
                "speaker":    m.group("speaker").strip(),
                "time_range": m.group("time").strip(),
            })

    return citations
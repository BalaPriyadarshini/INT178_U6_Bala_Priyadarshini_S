"""llm.py
LangChain ChatGroq LLM wrapper."""

from langchain_groq import ChatGroq

PRIMARY_MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"


def get_llm(model_name: str):
    return ChatGroq(
        model=model_name,
        temperature=0.2,
        max_tokens=1024
    )


def get_primary_llm():
    return get_llm(PRIMARY_MODEL)


def get_fallback_llm():
    return get_llm(FALLBACK_MODEL)
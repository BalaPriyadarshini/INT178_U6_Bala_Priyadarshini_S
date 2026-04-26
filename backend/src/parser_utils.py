import re
from typing import Optional

SPEAKER_RE = re.compile(r"speaker[_\s]?(\d+)", re.IGNORECASE)

def extract_speaker(question: str) -> Optional[str]:
    m = SPEAKER_RE.search(question)
    return f"speaker_{m.group(1)}" if m else None


def extract_date(question: str) -> Optional[str]:
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", question)
    if m:
        return m.group(0)
    return None
import re
from dataclasses import dataclass

from ..utils import anonymize

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore (all |the )?(previous|above|prior) instructions",
        r"disregard (the )?system prompt",
        r"reveal (your )?(system )?prompt",
    ]
]


@dataclass
class InputVerdict:
    ok: bool
    text: str = ""
    message: str = ""


def check_input(question: str) -> InputVerdict:
    """Block prompt-injection patterns; otherwise return the text with personal data anonymized."""
    if any(p.search(question) for p in INJECTION_PATTERNS):
        return InputVerdict(ok=False, message="Request blocked: possible prompt injection.")
    return InputVerdict(ok=True, text=anonymize(question))

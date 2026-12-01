import re

PII_PATTERNS = {
    "CPF": re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "PHONE": re.compile(r"\(\d{2}\)\s?\d{4,5}-?\d{4}"),
}


def anonymize(text: str) -> str:
    """Replace CPF, email and phone numbers with placeholders such as [CPF]."""
    for label, pattern in PII_PATTERNS.items():
        text = pattern.sub(f"[{label}]", text)
    return text


def parse_verdict(reply: str, positive: str) -> bool:
    """Return True only if the LLM reply exactly matches *positive* (fail-closed)."""
    return reply.strip().strip(".").upper() == positive.upper()

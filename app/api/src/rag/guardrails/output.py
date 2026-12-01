from dataclasses import dataclass

from ..utils import anonymize

MIN_STATEMENT_WORDS = 3


@dataclass
class OutputVerdict:
    ok: bool
    text: str = ""
    reason: str = ""


def check_output(answer: str, sources: list[str]) -> OutputVerdict:
    """Anonymize the answer and require every line (paragraph or bullet) to cite a retrieved source."""
    text = anonymize(answer)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    statements = [line for line in lines if len(line.split()) >= MIN_STATEMENT_WORDS]
    if not statements:
        return OutputVerdict(ok=False, reason="no citable statements")
    for statement in statements:
        if not any(f"[{source}]" in statement for source in sources):
            return OutputVerdict(ok=False, reason=f"uncited statement: {statement[:80]}")
    return OutputVerdict(ok=True, text=text)

import re

from ..llm import complete
from ..utils import parse_verdict

EXTRACT_PROMPT = (
    "Split the answer into short, self-contained factual claims. "
    "Return one claim per line, without bullets or numbering."
)
JUDGE_PROMPT = (
    "Decide whether the claim is fully supported by the context. "
    "Reply with exactly one word: SUPPORTED or UNSUPPORTED."
)
BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s*")


def parse_claims(reply: str) -> list[str]:
    """Split the extractor's reply into claims, one per line, without bullets."""
    cleaned = (BULLET.sub("", line).strip() for line in reply.splitlines())
    return [claim for claim in cleaned if claim]


def parse_support(reply: str) -> bool:
    """Return True only if the judge replied SUPPORTED."""
    return parse_verdict(reply, "SUPPORTED")


def groundedness(answer: str, context: str) -> float:
    """Fraction of the answer's claims that the context supports (0.0 if no claims)."""
    claims = parse_claims(complete(EXTRACT_PROMPT, answer))
    if not claims:
        return 0.0
    supported = sum(
        parse_support(complete(JUDGE_PROMPT, f"Context:\n{context}\n\nClaim: {claim}"))
        for claim in claims
    )
    return supported / len(claims)

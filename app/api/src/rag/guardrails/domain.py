from ..llm import complete
from ..utils import parse_verdict

DOMAIN = "swallowing physiology, videofluoroscopic swallowing study (VFSS) rating and the ASPEKT protocol"

JUDGE_PROMPT = (
    f"You decide whether a user question belongs to this domain: {DOMAIN}. "
    "Reply with exactly one word: IN or OUT."
)


def parse_judgement(reply: str) -> bool:
    """Return True only if the judge replied IN."""
    return parse_verdict(reply, "IN")


def is_in_domain(question: str) -> bool:
    """Ask the chat model whether the question is within the ASPEKT domain."""
    return parse_judgement(complete(JUDGE_PROMPT, question))

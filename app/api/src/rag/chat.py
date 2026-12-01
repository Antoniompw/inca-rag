import logging
from dataclasses import dataclass, field

from .config import settings
from .guardrails.domain import is_in_domain
from .guardrails.groundedness import groundedness
from .guardrails.input import check_input
from .guardrails.output import check_output
from .llm import complete
from .retrieval import search

SYSTEM_PROMPT = (
    "Answer using only the provided context. Cite the source name in brackets, "
    "e.g. [protocol.pdf]. If the context does not contain the answer, say so."
)

OUT_OF_DOMAIN = "This question is outside the scope of the ASPEKT protocol and swallowing assessment."
NOT_FOUND = "The answer is not in the available documents."
WITHHELD = "The answer could not be verified against the documents and was withheld. Try rephrasing the question."

log = logging.getLogger(__name__)


@dataclass
class AnswerResult:
    answer: str
    reason: str
    sources: list[str] = field(default_factory=list)
    withheld: bool = False
    max_score: float = 0.0

    def as_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": self.sources,
            "withheld": self.withheld,
            "reason": self.reason,
            "max_score": self.max_score,
        }


def answer(question: str) -> dict:
    """Answer a question through the full pipeline.

    Order: input filter, domain judge, retrieval with similarity threshold,
    generation, citation check, then groundedness check. Any failed check
    withholds the answer.
    """
    verdict = check_input(question)
    if not verdict.ok:
        return AnswerResult(answer=verdict.message, reason="blocked").as_dict()

    if not is_in_domain(verdict.text):
        return AnswerResult(answer=OUT_OF_DOMAIN, reason="out_of_domain").as_dict()

    all_hits = search(verdict.text)
    hits = [h for h in all_hits if h["score"] >= settings.min_similarity]
    max_score = max((h["score"] for h in all_hits), default=0.0)
    if not hits:
        return AnswerResult(answer=NOT_FOUND, reason="not_found", max_score=max_score).as_dict()

    sources = sorted({h["source"] for h in hits})
    context = "\n\n".join(f"[{h['source']}]\n{h['content']}" for h in hits)
    text = complete(SYSTEM_PROMPT, f"Context:\n{context}\n\nQuestion: {verdict.text}")
    checked = check_output(text, sources)
    if not checked.ok:
        log.warning("Answer withheld: %s", checked.reason)
        return AnswerResult(answer=WITHHELD, reason="citation", withheld=True, max_score=max_score).as_dict()
    score = groundedness(checked.text, context)
    if score < settings.groundedness_threshold:
        log.warning("Answer withheld: groundedness %.2f below %.2f", score, settings.groundedness_threshold)
        return AnswerResult(answer=WITHHELD, reason="groundedness", withheld=True, max_score=max_score).as_dict()
    return AnswerResult(answer=checked.text, reason="answered", sources=sources, max_score=max_score).as_dict()

from .config import settings
from .db import connect, vector_literal
from .llm import embed


def search(question: str, k: int = settings.top_k) -> list[dict]:
    """Return the k chunks most similar to the question, with source, content and score."""
    query = vector_literal(embed([question])[0])
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            WITH ranked AS (
                SELECT source, content, 1 - (embedding <=> %s::vector) AS score
                FROM chunks
                ORDER BY score DESC
                LIMIT %s
            )
            SELECT source, content, score FROM ranked
            """,
            (query, k),
        )
        return [
            {"source": source, "content": content, "score": float(score)}
            for source, content, score in cur.fetchall()
        ]

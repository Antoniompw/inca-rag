import psycopg

from .config import settings


def connect() -> psycopg.Connection:
    """Open a connection to the database named in DATABASE_URL."""
    return psycopg.connect(settings.database_url)


def vector_literal(vec: list[float]) -> str:
    """Format a vector as pgvector text literal; cast with ::vector in SQL."""
    return "[" + ",".join(map(str, vec)) + "]"

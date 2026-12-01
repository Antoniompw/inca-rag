import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime settings, read from environment variables with local defaults."""

    database_url: str = os.getenv("DATABASE_URL", "postgresql://inca:inca@localhost:5432/inca")
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    chat_model: str = os.getenv("CHAT_MODEL", "openai/gpt-4o-mini")
    corpus_dir: str = os.getenv("CORPUS_DIR", "corpus")
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Minimum cosine similarity for a chunk to count as relevant (out-of-scope guard)
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.5"))
    # Share of answer claims that must be supported by the context.
    # 0.8 follows common RAG faithfulness thresholds: allows one unsupported claim
    # in five (e.g. a connective phrase) without discarding otherwise sound answers.
    groundedness_threshold: float = float(os.getenv("GROUNDEDNESS_THRESHOLD", "0.8"))


settings = Settings()

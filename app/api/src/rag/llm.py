from functools import lru_cache

from openai import OpenAI

from .config import settings


@lru_cache
def _client() -> OpenAI:
    """OpenAI-compatible client for OpenRouter, created on first use."""
    return OpenAI(base_url=settings.openrouter_base_url, api_key=settings.openrouter_api_key)


@lru_cache
def _embedder() -> "SentenceTransformer":
    """Local embedding model, loaded once on first use."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts with the local model; vectors are normalised for cosine search."""
    return _embedder().encode(texts, normalize_embeddings=True).tolist()


def complete(system: str, user: str) -> str:
    """Send a system and user message to the chat model and return its reply text."""
    resp = _client().chat.completions.create(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content or ""

import hashlib
import logging
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from .db import connect, vector_literal
from .guardrails.input import check_input
from .llm import embed

CORPUS_EXTENSIONS = {".pdf", ".txt"}
log = logging.getLogger(__name__)


def read_text(filename: str, data: bytes) -> str:
    """Extract text from a PDF, or decode a text file from UTF-8, Windows-1252 or Latin-1."""
    if filename.lower().endswith(".pdf"):
        try:
            reader = PdfReader(BytesIO(data))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError(f"{filename}: unreadable PDF") from exc
    # Try UTF-8 (dropping any BOM), then Windows-1252 (common for Portuguese on Windows).
    # Latin-1 maps every byte, so it is the last resort and cannot fail.
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def chunk(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into windows of `size` characters that overlap by `overlap`."""
    step = size - overlap
    pieces = [text[i : i + size] for i in range(0, len(text), step)]
    return [p.strip() for p in pieces if p.strip()]


def screen_document(source: str, data: bytes) -> str:
    """Apply the question filter to a document and return its anonymized text."""
    verdict = check_input(read_text(source, data))
    if not verdict.ok:
        raise ValueError(f"{source}: {verdict.message}")
    return verdict.text


def ingest_document(source: str, data: bytes, screened_text: str | None = None) -> int:
    """Replace the indexed chunks of source with the chunks of data.

    Pass *screened_text* when the caller already ran screen_document() to avoid
    re-reading and re-filtering the same bytes a second time.
    """
    digest = hashlib.sha256(data).hexdigest()
    text = screened_text if screened_text is not None else screen_document(source, data)
    pieces = chunk(text)
    vectors = embed(pieces) if pieces else []
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE source = %s", (source,))
        for piece, vec in zip(pieces, vectors):
            cur.execute(
                "INSERT INTO chunks (source, file_hash, content, embedding) "
                "VALUES (%s, %s, %s, %s::vector)",
                (source, digest, piece, vector_literal(vec)),
            )
    return len(pieces)


def corpus_summary() -> dict[str, dict]:
    """Count indexed files and chunks per group (first folder of the source path)."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source ORDER BY source")
        rows = cur.fetchall()
    groups: dict[str, list[dict]] = {}
    for source, count in rows:
        group = source.split("/", 1)[0] if "/" in source else "other"
        groups.setdefault(group, []).append({"file": source, "chunks": count})
    return {
        group: {
            "files": len(items),
            "chunks": sum(item["chunks"] for item in items),
            "items": items,
        }
        for group, items in groups.items()
    }


def save_upload(corpus_dir: Path, filename: str, data: bytes) -> tuple[str, str]:
    """Validate an upload, store it under extension/ and return (source name, screened text).

    The screened text is returned so the caller can pass it straight to
    ingest_document() without processing the bytes a second time.
    """
    name = Path(filename).name
    if Path(name).suffix.lower() not in CORPUS_EXTENSIONS:
        raise ValueError("Only .pdf and .txt files are supported")
    screened = screen_document(name, data)
    target = corpus_dir / "extension" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return f"extension/{name}", screened


def ingest_corpus(folder: Path) -> dict[str, int]:
    """Index every supported file under folder whose content changed since last run."""
    if not folder.is_dir():
        return {}
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT DISTINCT source, file_hash FROM chunks")
        indexed = dict(cur.fetchall())

    loaded = {}
    on_disk = set()
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in CORPUS_EXTENSIONS:
            continue
        source = path.relative_to(folder).as_posix()
        on_disk.add(source)
        data = path.read_bytes()
        if indexed.get(source) != hashlib.sha256(data).hexdigest():
            try:
                loaded[source] = ingest_document(source, data)
            except ValueError as exc:
                log.warning("Skipped corpus file %s", exc)

    removed = sorted(set(indexed) - on_disk)
    if removed:
        with connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE source = ANY(%s)", (removed,))
        for source in removed:
            log.info("Removed chunks of deleted file %s", source)
    return loaded

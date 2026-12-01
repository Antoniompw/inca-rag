CREATE EXTENSION IF NOT EXISTS vector;

-- 1024 = output size of BAAI/bge-m3 (EMBEDDING_MODEL default)
CREATE TABLE IF NOT EXISTS chunks (
    id        BIGSERIAL PRIMARY KEY,
    source    TEXT NOT NULL,   -- relative path, e.g. base/protocolo.pdf
    file_hash TEXT,            -- SHA-256 of the file, used to detect changes
    content   TEXT NOT NULL,
    embedding vector(1024) NOT NULL
);

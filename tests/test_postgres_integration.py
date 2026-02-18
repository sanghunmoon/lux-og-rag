from __future__ import annotations

import os

import psycopg
import pytest


def _pg_conninfo() -> str:
    host = os.getenv("OG_RAG_PGHOST", "localhost")
    port = os.getenv("OG_RAG_PGPORT", "5433")
    dbname = os.getenv("OG_RAG_PGDATABASE", "og_rag")
    user = os.getenv("OG_RAG_PGUSER", "og_rag")
    password = os.getenv("OG_RAG_PGPASSWORD", "og_rag")
    return f"host={host} port={port} dbname={dbname} user={user} password={password}"


def test_postgres_pgvector_local_setup():
    try:
        conn = psycopg.connect(_pg_conninfo(), connect_timeout=3)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable for integration test: {exc}")
        return

    with conn:
        with conn.cursor() as cur:
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            assert cur.fetchone() == ("vector",)

            cur.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'public'"
            )
            table_count = cur.fetchone()[0]
            assert table_count >= 12

            cur.execute("SELECT '[1,2,3]'::vector <-> '[1,2,4]'::vector")
            distance = cur.fetchone()[0]
            assert distance > 0

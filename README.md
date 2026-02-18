# lux-og-rag

OG-RAG Studio starter for building an ontology-grounded RAG service.

## Included artifacts
- Core OG-RAG engine module: `src/og_rag/core.py`
  - Algorithm 1-style flattening with cycle guard
  - Algorithm 2-style retrieval (NS/NV + greedy hyperedge cover)
  - Line-separated dictionary context formatting including provenance
- Unit tests for flatten/retrieve: `tests/test_core.py`
- OpenAPI draft: `specs/openapi.yaml`
- PostgreSQL + pgvector DDL: `db/postgres_pgvector.sql`
- FastAPI service layout guide: `docs/fastapi_project_structure.md`

## Quick start
```bash
uv sync --dev
uv run pytest
```

## Local PostgreSQL (pgvector) setup
```bash
docker compose up -d postgres
docker compose ps
```

Connection info:
- host: `localhost`
- port: `5433`
- db: `og_rag`
- user/password: `og_rag` / `og_rag`

Schema bootstrap:
- `db/postgres_pgvector.sql` is auto-applied on first container init.

Quick verification:
```bash
PGPASSWORD=og_rag psql -h localhost -p 5433 -U og_rag -d og_rag -c "SELECT extname FROM pg_extension WHERE extname='vector';"
PGPASSWORD=og_rag psql -h localhost -p 5433 -U og_rag -d og_rag -c "SELECT COUNT(*) AS table_count FROM information_schema.tables WHERE table_schema='public';"
uv run pytest tests/test_postgres_integration.py
```

## Real paper data demo (arXiv)
```bash
uv run python examples/paper_ontology_demo.py \
  --query "retrieval augmented generation" \
  --question "Which papers discuss improving retrieval quality?" \
  --max-results 3
```

What it does:
- fetches public paper metadata/abstracts from arXiv API
- maps papers into ontology-aware `FactualBlock` objects
- flattens them into hyperedges/hypernodes
- runs OG-RAG retrieval and prints LLM-ready context with provenance

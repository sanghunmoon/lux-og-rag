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
python -m pip install -U pytest
pytest
```

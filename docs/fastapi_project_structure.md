# FastAPI Project Structure (OG-RAG Studio)

```text
src/
  app/
    main.py
    api/
      v1/
        domains.py
        ontologies.py
        documents.py
        jobs.py
        chat.py
        traces.py
        feedback.py
    core/
      config.py
      security.py
      logging.py
    db/
      session.py
      models/
    services/
      ingestion/
      mapping/
      graph_build/
      retrieval/
      generation/
      evaluation/
    repositories/
      domain_repo.py
      graph_repo.py
      trace_repo.py
    schemas/
      domain.py
      ontology.py
      chat.py
      trace.py
    workers/
      celery_app.py
      tasks/
        extract_chunk.py
        map_ontology.py
        build_hypergraph.py
    adapters/
      llm/
        gateway.py
      vector/
        pgvector_index.py
      storage/
        s3_client.py

tests/
  unit/
    test_flatten.py
    test_retrieve.py
  integration/
    test_chat_api.py
```

## Module responsibilities
- `services/retrieval`: Algorithm 2 (NS/NV dual top-k + greedy hyperedge cover).
- `services/graph_build`: Algorithm 1 flatten and hypernode/hyperedge materialization.
- `workers/tasks/map_ontology.py`: LLM JSON-LD mapping and schema repair loop.
- `api/v1/chat.py`: streaming answer endpoint with trace IDs.
- `api/v1/traces.py`: explainability payload (coverage, scores, provenance links).

## Recommended implementation order
1. `db` models + migrations.
2. `services/graph_build` and `services/retrieval` with unit tests.
3. worker tasks for ingest/mapping/build.
4. API endpoints + auth/RBAC.
5. trace/explain UI payload optimization.

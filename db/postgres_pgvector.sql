CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE workspace (
  id UUID PRIMARY KEY,
  name TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE domain (
  id UUID PRIMARY KEY,
  workspace_id UUID NOT NULL REFERENCES workspace(id),
  name TEXT NOT NULL,
  active_ontology_version_id UUID,
  active_graph_version_id UUID,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE ontology_version (
  id UUID PRIMARY KEY,
  domain_id UUID NOT NULL REFERENCES domain(id),
  version TEXT NOT NULL,
  jsonld_text TEXT NOT NULL,
  hash TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('UPLOADED','VALIDATED','ACTIVE','DEPRECATED')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE document (
  id UUID PRIMARY KEY,
  domain_id UUID NOT NULL REFERENCES domain(id),
  filename TEXT NOT NULL,
  storage_uri TEXT NOT NULL,
  mime TEXT NOT NULL,
  status TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE doc_chunk (
  id UUID PRIMARY KEY,
  document_id UUID NOT NULL REFERENCES document(id),
  chunk_index INT NOT NULL,
  text_storage_uri TEXT NOT NULL,
  token_count INT,
  sha256 TEXT NOT NULL,
  status TEXT NOT NULL
);

CREATE TABLE mapping_run (
  id UUID PRIMARY KEY,
  domain_id UUID NOT NULL REFERENCES domain(id),
  ontology_version_id UUID NOT NULL REFERENCES ontology_version(id),
  llm_model TEXT NOT NULL,
  prompt_hash TEXT NOT NULL,
  chunk_size INT NOT NULL,
  status TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at TIMESTAMPTZ
);

CREATE TABLE factual_block (
  id UUID PRIMARY KEY,
  mapping_run_id UUID NOT NULL REFERENCES mapping_run(id),
  chunk_id UUID NOT NULL REFERENCES doc_chunk(id),
  jsonld_storage_uri TEXT NOT NULL,
  parse_status TEXT NOT NULL,
  error_msg TEXT
);

CREATE TABLE graph_version (
  id UUID PRIMARY KEY,
  domain_id UUID NOT NULL REFERENCES domain(id),
  ontology_version_id UUID NOT NULL REFERENCES ontology_version(id),
  mapping_run_id UUID NOT NULL REFERENCES mapping_run(id),
  build_params_json JSONB NOT NULL,
  status TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE hypernode (
  id UUID PRIMARY KEY,
  graph_version_id UUID NOT NULL REFERENCES graph_version(id),
  key_text TEXT NOT NULL,
  value_text TEXT NOT NULL,
  key_path_json JSONB NOT NULL,
  provenance_json JSONB NOT NULL,
  key_vec vector(1536),
  value_vec vector(1536),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE hyperedge (
  id UUID PRIMARY KEY,
  graph_version_id UUID NOT NULL REFERENCES graph_version(id),
  source_factual_block_id UUID NOT NULL REFERENCES factual_block(id),
  chunk_id UUID NOT NULL REFERENCES doc_chunk(id),
  doc_id UUID NOT NULL REFERENCES document(id),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE hyperedge_node (
  edge_id UUID NOT NULL REFERENCES hyperedge(id),
  node_id UUID NOT NULL REFERENCES hypernode(id),
  position INT,
  PRIMARY KEY (edge_id, node_id)
);

CREATE TABLE retrieval_trace (
  id UUID PRIMARY KEY,
  message_id UUID NOT NULL,
  k INT NOT NULL,
  l INT NOT NULL,
  ns_nodes_json JSONB NOT NULL,
  nv_nodes_json JSONB NOT NULL,
  chosen_edges_json JSONB NOT NULL,
  scores_json JSONB NOT NULL,
  latency_ms INT NOT NULL
);

CREATE INDEX idx_hypernode_key_hnsw ON hypernode USING hnsw (key_vec vector_cosine_ops);
CREATE INDEX idx_hypernode_value_hnsw ON hypernode USING hnsw (value_vec vector_cosine_ops);
CREATE INDEX idx_hyperedge_graph_version ON hyperedge(graph_version_id);
CREATE INDEX idx_hyperedge_node_node ON hyperedge_node(node_id);

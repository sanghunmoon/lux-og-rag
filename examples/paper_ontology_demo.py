from __future__ import annotations

import argparse
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from og_rag.core import (
    FactualBlock,
    FactualTriple,
    Hyperedge,
    Hypergraph,
    Hypernode,
    OntologyTriple,
    RetrievalParams,
    cosine_sim,
    format_context_for_llm,
    flatten_factual_block,
    og_retrieve,
)


ARXIV_API_URL = "http://export.arxiv.org/api/query"


@dataclass(frozen=True)
class PaperRecord:
    paper_id: str
    title: str
    summary: str
    published: str
    authors: List[str]
    categories: List[str]
    source_url: str


class SimpleHashEmbedder:
    def __init__(self, dim: int = 128):
        self.dim = dim

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            idx = hash(token) % self.dim
            vec[idx] += 1.0
        return vec


class BruteForceHypernodeIndex:
    def __init__(self, hg: Hypergraph, embedder: SimpleHashEmbedder):
        self.hg = hg
        self.embedder = embedder
        self.key_vecs: Dict[str, Sequence[float]] = {}
        self.value_vecs: Dict[str, Sequence[float]] = {}
        for node_id, node in hg.nodes.items():
            self.key_vecs[node_id] = embedder.embed(node.key_text)
            self.value_vecs[node_id] = embedder.embed(node.value_text)

    def topk_by_key(self, query_vec: Sequence[float], k: int) -> List[Tuple[str, float]]:
        scored = [(node_id, cosine_sim(query_vec, node_vec)) for node_id, node_vec in self.key_vecs.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def topk_by_value(self, query_vec: Sequence[float], k: int) -> List[Tuple[str, float]]:
        scored = [(node_id, cosine_sim(query_vec, node_vec)) for node_id, node_vec in self.value_vecs.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def fetch_arxiv_papers(query: str, max_results: int) -> List[PaperRecord]:
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = f"{ARXIV_API_URL}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        xml_text = resp.read().decode("utf-8")

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    papers: List[PaperRecord] = []

    for entry in root.findall("atom:entry", ns):
        id_text = _clean(entry.findtext("atom:id", default="", namespaces=ns))
        title = _clean(entry.findtext("atom:title", default="", namespaces=ns))
        summary = _clean(entry.findtext("atom:summary", default="", namespaces=ns))
        published = _clean(entry.findtext("atom:published", default="", namespaces=ns))
        authors = [
            _clean(author.findtext("atom:name", default="", namespaces=ns))
            for author in entry.findall("atom:author", ns)
        ]
        categories = [cat.attrib.get("term", "") for cat in entry.findall("atom:category", ns)]
        paper_id = id_text.rsplit("/", 1)[-1]

        papers.append(
            PaperRecord(
                paper_id=paper_id,
                title=title,
                summary=summary,
                published=published,
                authors=[a for a in authors if a],
                categories=[c for c in categories if c],
                source_url=id_text,
            )
        )

    return papers


def build_ontology_schema() -> List[OntologyTriple]:
    return [
        OntologyTriple(subject="Paper", attribute="title", phi=True),
        OntologyTriple(subject="Paper", attribute="publishedAt", phi=True),
        OntologyTriple(subject="Paper", attribute="summary", phi=True),
        OntologyTriple(subject="Paper", attribute="hasAuthor", object_entity="Author"),
        OntologyTriple(subject="Author", attribute="name", phi=True),
        OntologyTriple(subject="Paper", attribute="hasCategory", object_entity="Category"),
        OntologyTriple(subject="Category", attribute="code", phi=True),
    ]


def paper_to_factual_block(paper: PaperRecord, idx: int) -> FactualBlock:
    paper_entity = f"Paper_{idx}"
    triples: List[FactualTriple] = [
        FactualTriple(paper_entity, "title", paper.title),
        FactualTriple(paper_entity, "publishedAt", paper.published),
        FactualTriple(paper_entity, "summary", paper.summary),
    ]
    entity_set = {paper_entity}

    for a_idx, author in enumerate(paper.authors):
        author_entity = f"Author_{idx}_{a_idx}"
        triples.append(FactualTriple(paper_entity, "hasAuthor", author_entity))
        triples.append(FactualTriple(author_entity, "name", author))
        entity_set.add(author_entity)

    for c_idx, category in enumerate(paper.categories):
        category_entity = f"Category_{idx}_{c_idx}"
        triples.append(FactualTriple(paper_entity, "hasCategory", category_entity))
        triples.append(FactualTriple(category_entity, "code", category))
        entity_set.add(category_entity)

    return FactualBlock(triples=triples, entity_set=entity_set)


def build_hypergraph(papers: List[PaperRecord]) -> Hypergraph:
    nodes: Dict[str, Hypernode] = {}
    edges: Dict[str, Hyperedge] = {}
    node_to_edges: Dict[str, List[str]] = {}

    node_i = 0
    edge_i = 0
    for idx, paper in enumerate(papers):
        block = paper_to_factual_block(paper, idx)
        flattened = flatten_factual_block(block)
        for fb in flattened:
            edge_i += 1
            edge_id = f"e{edge_i}"
            edge_nodes: List[Hypernode] = []
            for key_text, value_text in fb.items():
                node_i += 1
                node_id = f"n{node_i}"
                key_path = tuple(key_text.split(" "))
                node = Hypernode(id=node_id, key_text=key_text, value_text=value_text, key_path=key_path)
                nodes[node_id] = node
                edge_nodes.append(node)
                node_to_edges.setdefault(node_id, []).append(edge_id)

            edges[edge_id] = Hyperedge(
                id=edge_id,
                nodes=edge_nodes,
                provenance={
                    "source": "arxiv",
                    "paper_id": paper.paper_id,
                    "paper_title": paper.title,
                    "paper_url": paper.source_url,
                },
            )

    return Hypergraph(nodes=nodes, edges=edges, node_to_edges=node_to_edges)


def run_demo(query: str, question: str, max_results: int, k: int, l_edges: int) -> None:
    papers = fetch_arxiv_papers(query=query, max_results=max_results)
    if not papers:
        print("No papers fetched from arXiv.")
        return

    ontology = build_ontology_schema()
    hg = build_hypergraph(papers)

    embedder = SimpleHashEmbedder(dim=128)
    index = BruteForceHypernodeIndex(hg=hg, embedder=embedder)
    retrieved = og_retrieve(
        query=question,
        embedder=embedder,
        index=index,
        hg=hg,
        params=RetrievalParams(k=k, L=l_edges),
    )

    print(f"Fetched papers: {len(papers)}")
    for p in papers:
        print(f"- {p.paper_id}: {p.title}")
    print()
    print(f"Ontology schema triples: {len(ontology)}")
    for t in ontology:
        if t.phi:
            print(f"- ({t.subject}, {t.attribute}, phi)")
        else:
            print(f"- ({t.subject}, {t.attribute}, {t.object_entity})")
    print()
    print(f"Hypergraph: {len(hg.nodes)} nodes, {len(hg.edges)} edges")
    print(f"Retrieved edge IDs: {retrieved.chosen_edge_ids}")
    print("Context for LLM:")
    print(format_context_for_llm(retrieved.chosen_edges))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build OG-RAG ontology/hypergraph from arXiv papers.")
    parser.add_argument("--query", default="retrieval augmented generation", help="arXiv search query")
    parser.add_argument("--question", default="What are recent methods for retrieval augmented generation?", help="User question")
    parser.add_argument("--max-results", type=int, default=3, help="Number of papers to fetch")
    parser.add_argument("--k", type=int, default=5, help="Top-k for NS/NV retrieval")
    parser.add_argument("--l-edges", type=int, default=3, help="Max chosen edges")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(
        query=args.query,
        question=args.question,
        max_results=args.max_results,
        k=args.k,
        l_edges=args.l_edges,
    )

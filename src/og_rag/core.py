from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple
import math
import json


@dataclass(frozen=True)
class OntologyTriple:
    """Ontology O ⊆ S × A × (S ∪ {ϕ})."""

    subject: str
    attribute: str
    object_entity: Optional[str] = None
    phi: bool = False


@dataclass(frozen=True)
class Hypernode:
    """A key-value node (path key, leaf value)."""

    id: str
    key_text: str
    value_text: str
    key_path: Tuple[str, ...]


@dataclass
class Hyperedge:
    """A flattened factual block represented as a set/list of hypernodes."""

    id: str
    nodes: List[Hypernode]
    provenance: Dict[str, Any]


@dataclass
class Hypergraph:
    """Hypergraph with node/edge maps and node->edge inverted index."""

    nodes: Dict[str, Hypernode]
    edges: Dict[str, Hyperedge]
    node_to_edges: Dict[str, List[str]]


class Embedder(Protocol):
    def embed(self, text: str) -> Sequence[float]:
        """Return embedding vector for text."""


class HypernodeVectorIndex(Protocol):
    def topk_by_key(self, query_vec: Sequence[float], k: int) -> List[Tuple[str, float]]:
        """Return top-k [(node_id, score)] for key embeddings."""

    def topk_by_value(self, query_vec: Sequence[float], k: int) -> List[Tuple[str, float]]:
        """Return top-k [(node_id, score)] for value embeddings."""


@dataclass
class FactualTriple:
    subject: str
    attribute: str
    value: str


@dataclass
class FactualBlock:
    triples: List[FactualTriple]
    entity_set: Set[str]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2norm(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = l2norm(a), l2norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return dot(a, b) / (na * nb)


def flatten_factual_block(block: FactualBlock, concat_sep: str = " ") -> List[Dict[str, str]]:
    """
    Algorithm 1 style flatten from nested entity graph into path-to-leaf dicts.

    Notes:
    - root entities are inferred as subjects not referenced by any other entity value.
    - cycles are guarded by a per-path visited set to avoid infinite recursion.
    - output is de-duplicated in stable insertion order.
    """

    adj: Dict[str, List[Tuple[str, str]]] = {}
    for triple in block.triples:
        adj.setdefault(triple.subject, []).append((triple.attribute, triple.value))

    referenced_entities = {t.value for t in block.triples if t.value in block.entity_set}
    roots = [entity for entity in block.entity_set if entity not in referenced_entities] or sorted(block.entity_set)

    flattened_blocks: List[Dict[str, str]] = []

    def dfs(subject: str, prefix_tokens: List[str], acc: Dict[str, str], path_entities: Set[str]) -> None:
        local_emitted = False
        for attr, value in adj.get(subject, []):
            if value in block.entity_set:
                if value in path_entities:
                    continue
                dfs(
                    value,
                    prefix_tokens + [subject, attr, value],
                    dict(acc),
                    path_entities | {value},
                )
            else:
                key_text = concat_sep.join(prefix_tokens + [subject, attr])
                acc[key_text] = value
                local_emitted = True

        if acc and (local_emitted or not adj.get(subject, [])):
            flattened_blocks.append(acc)

    for root in roots:
        dfs(root, [], {}, {root})

    unique: List[Dict[str, str]] = []
    seen = set()
    for item in flattened_blocks:
        canonical = tuple(sorted(item.items()))
        if canonical in seen:
            continue
        seen.add(canonical)
        unique.append(item)
    return unique


@dataclass
class RetrievalParams:
    k: int = 5
    L: int = 5


@dataclass
class RetrievedContext:
    chosen_edge_ids: List[str]
    chosen_edges: List[Hyperedge]
    ns: List[Tuple[str, float]]
    nv: List[Tuple[str, float]]


def greedy_cover_hyperedges(hg: Hypergraph, target_node_ids: Set[str], max_edges: int) -> List[str]:
    """
    Greedy cover for relevant hypernodes.

    Deterministic tie-break:
    1) highest uncovered node count
    2) smaller edge size (more focused context)
    3) lexicographically smaller edge id
    """

    uncovered = set(target_node_ids)
    chosen: List[str] = []
    candidate_edges: Set[str] = set()

    for node_id in uncovered:
        candidate_edges.update(hg.node_to_edges.get(node_id, []))

    while uncovered and len(chosen) < max_edges and candidate_edges:
        best_edge_id: Optional[str] = None
        best_cover = 0
        best_size = math.inf

        for edge_id in sorted(candidate_edges):
            edge = hg.edges[edge_id]
            cover = sum(1 for node in edge.nodes if node.id in uncovered)
            size = len(edge.nodes)
            better = (
                cover > best_cover
                or (cover == best_cover and size < best_size)
                or (cover == best_cover and size == best_size and (best_edge_id is None or edge_id < best_edge_id))
            )
            if better:
                best_cover = cover
                best_size = size
                best_edge_id = edge_id

        if best_edge_id is None or best_cover == 0:
            break

        chosen.append(best_edge_id)
        candidate_edges.discard(best_edge_id)
        for node in hg.edges[best_edge_id].nodes:
            uncovered.discard(node.id)

    return chosen


def og_retrieve(
    query: str,
    embedder: Embedder,
    index: HypernodeVectorIndex,
    hg: Hypergraph,
    params: RetrievalParams,
) -> RetrievedContext:
    qvec = embedder.embed(query)
    ns = index.topk_by_key(qvec, params.k)
    nv = index.topk_by_value(qvec, params.k)

    target_node_ids = {node_id for node_id, _ in ns} | {node_id for node_id, _ in nv}
    chosen_edge_ids = greedy_cover_hyperedges(hg, target_node_ids, params.L)

    return RetrievedContext(
        chosen_edge_ids=chosen_edge_ids,
        chosen_edges=[hg.edges[edge_id] for edge_id in chosen_edge_ids],
        ns=ns,
        nv=nv,
    )


def format_context_for_llm(chosen_edges: List[Hyperedge]) -> str:
    """Render line-separated dictionary facts for generation prompts."""

    lines: List[str] = []
    for edge in chosen_edges:
        facts = {node.key_text: node.value_text for node in edge.nodes}
        lines.append(
            json.dumps(
                {
                    "edge_id": edge.id,
                    "facts": facts,
                    "provenance": edge.provenance,
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(lines)

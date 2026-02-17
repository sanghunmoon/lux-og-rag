import json

from og_rag.core import (
    FactualBlock,
    FactualTriple,
    Hyperedge,
    Hypergraph,
    Hypernode,
    RetrievalParams,
    flatten_factual_block,
    format_context_for_llm,
    og_retrieve,
)


class DummyEmbedder:
    def embed(self, text: str):
        return [1.0, 0.0]


class DummyIndex:
    def topk_by_key(self, query_vec, k):
        return [("n1", 0.9), ("n2", 0.8)][:k]

    def topk_by_value(self, query_vec, k):
        return [("n3", 0.85), ("n2", 0.7)][:k]


def test_flatten_factual_block_nested_entities():
    block = FactualBlock(
        triples=[
            FactualTriple("Crop", "hasGrowingZone", "Zone"),
            FactualTriple("Zone", "name", "Madhya Pradesh"),
            FactualTriple("Crop", "seedName", "Soybean-123"),
        ],
        entity_set={"Crop", "Zone"},
    )

    flattened = flatten_factual_block(block)
    assert flattened
    assert any(
        "Crop hasGrowingZone Zone Zone name" in fb and fb["Crop hasGrowingZone Zone Zone name"] == "Madhya Pradesh"
        for fb in flattened
    )


def test_flatten_handles_cycle_without_infinite_recursion():
    block = FactualBlock(
        triples=[
            FactualTriple("A", "toB", "B"),
            FactualTriple("B", "toA", "A"),
            FactualTriple("B", "name", "NodeB"),
        ],
        entity_set={"A", "B"},
    )

    flattened = flatten_factual_block(block)
    assert flattened
    assert any("B name" in " ".join(fb.keys()) for fb in flattened)


def test_og_retrieve_and_context_formatting_with_provenance():
    n1 = Hypernode("n1", "Crop seedName", "Soybean-123", ("Crop", "seedName"))
    n2 = Hypernode("n2", "Crop category", "Oilseed", ("Crop", "category"))
    n3 = Hypernode("n3", "Zone name", "Madhya Pradesh", ("Zone", "name"))

    e1 = Hyperedge("e1", [n1, n3], {"chunk_id": "c1", "doc_id": "d1"})
    e2 = Hyperedge("e2", [n2], {"chunk_id": "c2", "doc_id": "d2"})

    hg = Hypergraph(
        nodes={"n1": n1, "n2": n2, "n3": n3},
        edges={"e1": e1, "e2": e2},
        node_to_edges={"n1": ["e1"], "n2": ["e2"], "n3": ["e1"]},
    )

    result = og_retrieve("Which soybean in MP?", DummyEmbedder(), DummyIndex(), hg, RetrievalParams(k=2, L=2))

    assert result.chosen_edge_ids[0] == "e1"
    formatted = format_context_for_llm(result.chosen_edges)
    first_line = json.loads(formatted.splitlines()[0])
    assert first_line["edge_id"] == "e1"
    assert first_line["provenance"]["chunk_id"] == "c1"
    assert "Madhya Pradesh" in formatted

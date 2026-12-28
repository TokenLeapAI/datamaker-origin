from __future__ import annotations

import random
from typing import Any

START = "EMPTY"
LINKS = ("L1", "L2", "L3")

# Figure 1 topology. Numeric paper weights are unpublished, so valid edges are equal.
# L3 outgoing edges are a stand-in so chains longer than the figure example can continue.
EDGES: dict[str, list[str]] = {
    START: ["L1", "L2", "L3"],
    "L1": ["L2", "L3"],
    "L2": ["L1", "L3"],
    "L3": ["L1", "L2"],
}


def graph_payload() -> dict[str, Any]:
    vertices = [START, *LINKS]
    edges = []
    for src, dests in EDGES.items():
        weight = 1.0 / len(dests)
        for dst in dests:
            edges.append({"src": src, "dst": dst, "weight": weight})
    return {"vertices": vertices, "edges": edges, "start": START}


def sample_chain(length: int, rng: random.Random) -> list[str]:
    if length < 1:
        raise ValueError("conversation length must be >= 1")
    node = START
    chain: list[str] = []
    for _ in range(length):
        dests = EDGES[node]
        node = rng.choice(dests)
        chain.append(node)
    return chain

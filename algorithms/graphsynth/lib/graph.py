from __future__ import annotations

import math
from collections import defaultdict


def attribute_index(kg: dict) -> list[str]:
    names = []
    seen = set()
    for attrs in kg.get("entity_attributes", {}).values():
        for attr in attrs:
            if attr not in seen:
                seen.add(attr)
                names.append(attr)
    for attr in kg.get("attributes", []):
        if attr not in seen:
            seen.add(attr)
            names.append(attr)
    return names


def build_factor_graph(kg: dict, beta: float) -> dict:
    attrs = attribute_index(kg)
    n_ent = max(1, len(kg.get("entities", [])))
    freq = {a: 0 for a in attrs}
    co = defaultdict(int)
    for entity, labels in kg.get("entity_attributes", {}).items():
        uniq = sorted(set(labels))
        for a in uniq:
            freq[a] = freq.get(a, 0) + 1
        for i, a in enumerate(uniq):
            for b in uniq[i + 1 :]:
                co[(a, b)] += 1
                co[(b, a)] += 1
    unary = {}
    for a in attrs:
        p = max(freq.get(a, 0), 1) / n_ent
        unary[a] = math.log(p)
    pmi = {}
    for i, a in enumerate(attrs):
        for b in attrs[i + 1 :]:
            p_ab = co[(a, b)] / n_ent
            p_a = max(freq.get(a, 0), 1) / n_ent
            p_b = max(freq.get(b, 0), 1) / n_ent
            score = math.log(p_ab / (p_a * p_b)) if p_ab > 0 else -1.0
            pmi[f"{a}||{b}"] = score
    exclusive = kg.get("exclusive_groups", [])
    return {
        "attributes": attrs,
        "unary": unary,
        "pmi": pmi,
        "beta": beta,
        "exclusive_groups": exclusive,
        "freq": freq,
    }


def energy(state: dict[str, int], graph: dict) -> float:
    attrs = graph["attributes"]
    e = 0.0
    for a in attrs:
        if state.get(a):
            e -= graph["unary"].get(a, 0.0)
    beta = graph["beta"]
    for i, a in enumerate(attrs):
        if not state.get(a):
            continue
        for b in attrs[i + 1 :]:
            if state.get(b):
                e -= beta * graph["pmi"].get(f"{a}||{b}", graph["pmi"].get(f"{b}||{a}", 0.0))
    return e


def valid_state(state: dict[str, int], exclusive_groups: list[list[str]]) -> bool:
    for group in exclusive_groups:
        if sum(int(state.get(a, 0)) for a in group) != 1:
            return False
    return True


def two_hop_entities(kg: dict, selected: list[str]) -> list[str]:
    selected_set = set(selected)
    seeds = [
        ent
        for ent, attrs in kg.get("entity_attributes", {}).items()
        if selected_set.intersection(attrs)
    ]
    neighbors = set(seeds)
    triples = kg.get("triples", [])
    for _ in range(2):
        frontier = set(neighbors)
        for h, _r, t in triples:
            if h in frontier:
                neighbors.add(t)
            if t in frontier:
                neighbors.add(h)
    return sorted(neighbors)

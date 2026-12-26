from __future__ import annotations

import math
import random

from lib.graph import energy, valid_state


def init_state(graph: dict, rng: random.Random) -> dict[str, int]:
    state = {a: 0 for a in graph["attributes"]}
    exclusive = graph.get("exclusive_groups") or []
    exclusive_flat = {a for group in exclusive for a in group}
    for group in exclusive:
        pick = rng.choice(group)
        state[pick] = 1
    for a in graph["attributes"]:
        if a not in exclusive_flat:
            state[a] = 1 if rng.random() < 0.5 else 0
    if not valid_state(state, exclusive):
        for group in exclusive:
            for a in group:
                state[a] = 0
            state[rng.choice(group)] = 1
    return state


def drift_move(state: dict[str, int], graph: dict, rng: random.Random) -> dict[str, int]:
    exclusive_flat = {a for group in graph.get("exclusive_groups") or [] for a in group}
    free = [a for a in graph["attributes"] if a not in exclusive_flat]
    nxt = dict(state)
    if not free:
        return nxt
    attr = rng.choice(free)
    nxt[attr] = 1 - int(nxt.get(attr, 0))
    return nxt


def swap_move(state: dict[str, int], graph: dict, rng: random.Random) -> dict[str, int]:
    groups = [g for g in (graph.get("exclusive_groups") or []) if len(g) >= 2]
    nxt = dict(state)
    if not groups:
        return nxt
    group = rng.choice(groups)
    on = [a for a in group if nxt.get(a)]
    off = [a for a in group if not nxt.get(a)]
    if not on or not off:
        return nxt
    i, j = rng.choice(on), rng.choice(off)
    nxt[i], nxt[j] = 0, 1
    return nxt


def mh_sample(graph: dict, *, steps: int, temperature: float, gamma: float, rng: random.Random) -> tuple[dict[str, int], list[dict]]:
    state = init_state(graph, rng)
    trace = []
    for step in range(steps):
        use_drift = rng.random() < gamma
        proposal = drift_move(state, graph, rng) if use_drift else swap_move(state, graph, rng)
        move = "drift" if use_drift else "swap"
        if not valid_state(proposal, graph.get("exclusive_groups") or []):
            trace.append({"step": step, "move": move, "accepted": False, "reason": "invalid"})
            continue
        e_old = energy(state, graph)
        e_new = energy(proposal, graph)
        # P ∝ exp(-E / τ)
        log_alpha = (-e_new + e_old) / max(temperature, 1e-6)
        accept = log_alpha >= 0 or rng.random() < math.exp(log_alpha)
        if accept:
            state = proposal
        selected = [a for a, v in state.items() if v]
        trace.append({"step": step, "move": move, "accepted": accept, "n_on": len(selected)})
    return state, trace


def selected_attrs(state: dict[str, int]) -> list[str]:
    return [a for a, v in state.items() if v]

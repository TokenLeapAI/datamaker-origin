"""MDP state transitions for graph exploration (Sec. 3.1.2)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from lib.answer import answers_match
from lib.graph import TextualGraph, Triple, format_entity_list, format_triple_list
from lib.parse import ParsedAction


@dataclass
class GraphState:
    question: str
    question_entities: list[str]
    answers: list[str]
    current: list[Triple] = field(default_factory=list)
    perception: list[Triple] = field(default_factory=list)
    subgraph: list[Triple] = field(default_factory=list)
    history: list[str] = field(default_factory=list)

    def clone(self) -> GraphState:
        return GraphState(
            question=self.question,
            question_entities=list(self.question_entities),
            answers=list(self.answers),
            current=list(self.current),
            perception=list(self.perception),
            subgraph=list(self.subgraph),
            history=list(self.history),
        )


@dataclass
class TrajectoryStep:
    step: int
    thought: str
    action: str
    objects: list[str]
    current_graph_state: list[str]
    action_history: list[str]
    perception: list[str]
    subgraph: list[str]
    state_text: str


@dataclass
class Trajectory:
    seed_id: str
    question: str
    question_entities: list[str]
    answers: list[str]
    rollout_kind: str
    steps: list[TrajectoryStep]
    predicted_answers: list[str]
    kept: bool
    drop_reason: str | None = None


def serialize_state_text(state: GraphState) -> str:
    return (
        f"Question: {state.question}\n"
        f"Entities in Question: {format_entity_list(state.question_entities)}\n"
        f"Current Graph State: {format_triple_list(state.current)}\n"
        f"Action History: {'; '.join(state.history) if state.history else '[]'}"
    )


def format_history_line(step_no: int, action: str, objects: list[str]) -> str:
    if action == "Finish":
        return f"step {step_no}, Finish, Answer: {objects!r}"
    return f"step {step_no}, {action}, Objects: {objects!r}"


def apply_action(
    state: GraphState,
    graph: TextualGraph,
    parsed: ParsedAction,
    *,
    step_no: int,
) -> tuple[GraphState, str | None]:
    """Apply Explore / Choose / Finish. Returns (new_state, error_or_None)."""
    new_state = state.clone()
    action = parsed.action
    objects = list(parsed.objects)

    if action == "Explore Entity":
        missing = [e for e in objects if not graph.has_entity(e)]
        if missing:
            return state, f"unknown_entities:{missing}"
        explored = graph.explore(objects)
        # Paper prompt: after Explore, Current Graph State is the explored neighborhood.
        new_state.current = explored
        # Accumulate perception window
        seen = {t.format() for t in new_state.perception}
        for triple in explored:
            key = triple.format()
            if key not in seen:
                new_state.perception.append(triple)
                seen.add(key)
    elif action == "Choose Relation":
        chosen: list[Triple] = []
        current_map = {t.format(): t for t in new_state.current}
        for obj in objects:
            parsed_t = Triple.parse(obj)
            key = parsed_t.format() if parsed_t else obj.strip()
            triple = current_map.get(key) or graph.lookup(key)
            if triple is None or key not in current_map:
                return state, f"choose_not_in_current:{obj}"
            chosen.append(current_map[key])
        # Attention: only chosen triples remain in Current Graph State
        new_state.current = chosen
        new_state.subgraph = list(chosen)
    elif action == "Finish":
        pass
    else:
        return state, f"unknown_action:{action}"

    new_state.history.append(format_history_line(step_no, action, objects))
    return new_state, None


def prompt_fields(state: GraphState) -> dict[str, str]:
    return {
        "question": state.question,
        "question_entities": format_entity_list(state.question_entities),
        "current_graph_state": format_triple_list(state.current),
        "action_history": "; ".join(state.history) if state.history else "[]",
    }


def random_policy_action(
    state: GraphState,
    graph: TextualGraph,
    rng: random.Random,
    *,
    step_no: int,
    t_max: int,
) -> ParsedAction:
    """Stand-in random explorer (paper mentions random candidates; algorithm INA)."""
    # Finish if GT literals/entities appear as tails/heads in current state
    current_values = {t.head for t in state.current} | {t.tail for t in state.current}
    gt = set(state.answers)
    if gt and gt.issubset(current_values):
        return ParsedAction(
            thought="Random policy: ground-truth answers visible in current state.",
            action="Finish",
            objects=list(state.answers),
        )
    if step_no >= t_max:
        # Do not inject GT; emit visible candidates (likely dropped by answer filter)
        guess = [v for v in current_values if v not in state.question_entities]
        rng.shuffle(guess)
        return ParsedAction(
            thought="Random policy: hit T_max; finishing with visible non-question nodes.",
            action="Finish",
            objects=guess[: max(1, len(state.answers))] or list(current_values)[:1] or ["unknown"],
        )

    if not state.current:
        entities = list(state.question_entities) or list(
            {t.head for t in graph.triples[:3]}
        )
        return ParsedAction(
            thought="Random policy: explore question entities.",
            action="Explore Entity",
            objects=entities[:2],
        )

    # Alternate Choose then Explore
    if step_no % 2 == 1:
        # Choose: prefer triples whose relation tokens overlap the question
        q_tokens = set(state.question.casefold().replace("[", " ").replace("]", " ").split())
        scored: list[tuple[int, Triple]] = []
        for triple in state.current:
            rel_tokens = set(triple.relation.casefold().replace("_", " ").split())
            score = len(q_tokens & rel_tokens)
            scored.append((score, triple))
        scored.sort(key=lambda x: (-x[0], x[1].format()))
        k = min(len(scored), max(1, rng.randint(1, 3)))
        chosen = [t for _, t in scored[:k]]
        # shuffle slightly among top ties
        rng.shuffle(chosen)
        return ParsedAction(
            thought="Random policy: choose relation subset biased by question tokens.",
            action="Choose Relation",
            objects=[t.format() for t in chosen],
        )

    # Explore newly seen entities from current triples
    candidates = []
    for triple in state.current:
        for ent in (triple.head, triple.tail):
            if ent not in state.question_entities:
                candidates.append(ent)
    if not candidates:
        candidates = list(state.question_entities)
    rng.shuffle(candidates)
    return ParsedAction(
        thought="Random policy: explore neighboring entities.",
        action="Explore Entity",
        objects=candidates[:2] or list(state.question_entities)[:1],
    )


def finalize_trajectory(
    *,
    seed_id: str,
    state: GraphState,
    steps: list[TrajectoryStep],
    rollout_kind: str,
    predicted_answers: list[str],
    finished: bool,
) -> Trajectory:
    if not finished:
        return Trajectory(
            seed_id=seed_id,
            question=state.question,
            question_entities=list(state.question_entities),
            answers=list(state.answers),
            rollout_kind=rollout_kind,
            steps=steps,
            predicted_answers=predicted_answers,
            kept=False,
            drop_reason="no_finish",
        )
    kept = answers_match(predicted_answers, state.answers)
    return Trajectory(
        seed_id=seed_id,
        question=state.question,
        question_entities=list(state.question_entities),
        answers=list(state.answers),
        rollout_kind=rollout_kind,
        steps=steps,
        predicted_answers=predicted_answers,
        kept=kept,
        drop_reason=None if kept else "answer_mismatch",
    )

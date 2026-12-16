"""Trajectory refinement into shortest answer-consistent subsequence (Sec. 3.1.3)."""

from __future__ import annotations

from lib.graph import TextualGraph, Triple, format_entity_list, format_triple_list
from lib.mdp import GraphState, Trajectory, TrajectoryStep, format_history_line


def extract_golden_subgraph(traj: Trajectory) -> list[Triple]:
    """Union of Choose-retained triples, plus any that mention a GT answer."""
    seen: set[str] = set()
    golden: list[Triple] = []

    def _add(parsed: Triple | None) -> None:
        if parsed is None:
            return
        key = parsed.format()
        if key in seen:
            return
        seen.add(key)
        golden.append(parsed)

    for step in traj.steps:
        if step.action != "Choose Relation":
            continue
        for obj in step.objects:
            _add(Triple.parse(obj))

    # Prefer triples that directly mention a ground-truth answer string
    answer_norms = {a.strip().casefold() for a in traj.answers}
    for step in traj.steps:
        for formatted in step.current_graph_state + step.subgraph:
            parsed = Triple.parse(formatted)
            if parsed is None:
                continue
            if (
                parsed.head.strip().casefold() in answer_norms
                or parsed.tail.strip().casefold() in answer_norms
            ):
                _add(parsed)

    if golden:
        return golden
    if not traj.steps:
        return []
    for formatted in traj.steps[-1].subgraph:
        _add(Triple.parse(formatted))
    return golden


def _state_text_before(state: GraphState) -> str:
    return (
        f"Question: {state.question}\n"
        f"Entities in Question: {format_entity_list(state.question_entities)}\n"
        f"Current Graph State: {format_triple_list(state.current)}\n"
        f"Action History: {'; '.join(state.history) if state.history else '[]'}"
    )


def refine_trajectory(traj: Trajectory, graph: TextualGraph) -> Trajectory | None:
    """Construct a short Explore→Choose chain covering the golden subgraph.

    Stand-in for exhaustive argmin over F_i (algorithm details not in the paper).
    """
    if not traj.kept or not traj.steps:
        return None

    golden = extract_golden_subgraph(traj)
    if not golden:
        return traj

    entity_order: list[str] = []
    seen_ent: set[str] = set()
    for ent in traj.question_entities:
        if ent not in seen_ent:
            entity_order.append(ent)
            seen_ent.add(ent)
    for triple in golden:
        for ent in (triple.head, triple.tail):
            if ent not in seen_ent:
                entity_order.append(ent)
                seen_ent.add(ent)

    state = GraphState(
        question=traj.question,
        question_entities=list(traj.question_entities),
        answers=list(traj.answers),
    )
    steps: list[TrajectoryStep] = []
    step_no = 0
    remaining = {t.format(): t for t in golden}
    blocked: set[str] = set()
    safety = 0

    while remaining and safety < 32:
        safety += 1
        best_ent = None
        best_cover = -1
        for ent in entity_order:
            if ent in blocked:
                continue
            cover = sum(1 for t in remaining.values() if ent in (t.head, t.tail))
            if cover > best_cover:
                best_cover = cover
                best_ent = ent
        if best_ent is None or best_cover <= 0:
            break

        step_no += 1
        state_text = _state_text_before(state)
        explored = graph.explore([best_ent])
        state.current = explored
        seen_p = {t.format() for t in state.perception}
        for triple in explored:
            if triple.format() not in seen_p:
                state.perception.append(triple)
                seen_p.add(triple.format())
        state.history.append(format_history_line(step_no, "Explore Entity", [best_ent]))
        steps.append(
            TrajectoryStep(
                step=step_no,
                thought=f"Refined: explore '{best_ent}' to uncover golden triples.",
                action="Explore Entity",
                objects=[best_ent],
                current_graph_state=[t.format() for t in explored],
                action_history=list(state.history),
                perception=[t.format() for t in state.perception],
                subgraph=[t.format() for t in state.subgraph],
                state_text=state_text,
            )
        )

        visible = {t.format(): t for t in state.current}
        choose_objs = [k for k in remaining if k in visible]
        if not choose_objs:
            blocked.add(best_ent)
            continue

        step_no += 1
        state_text = _state_text_before(state)
        chosen = [visible[k] for k in choose_objs]
        state.current = chosen
        merged = {t.format(): t for t in state.subgraph}
        for triple in chosen:
            merged[triple.format()] = triple
        state.subgraph = list(merged.values())
        state.history.append(
            format_history_line(step_no, "Choose Relation", [t.format() for t in chosen])
        )
        for key in choose_objs:
            remaining.pop(key, None)
        steps.append(
            TrajectoryStep(
                step=step_no,
                thought="Refined: keep only golden triples needed for the answer.",
                action="Choose Relation",
                objects=[t.format() for t in chosen],
                current_graph_state=[t.format() for t in chosen],
                action_history=list(state.history),
                perception=[t.format() for t in state.perception],
                subgraph=[t.format() for t in state.subgraph],
                state_text=state_text,
            )
        )

    if remaining:
        return traj

    step_no += 1
    state_text = _state_text_before(state)
    state.history.append(format_history_line(step_no, "Finish", list(traj.answers)))
    steps.append(
        TrajectoryStep(
            step=step_no,
            thought="Refined: sufficient golden evidence; finish with ground-truth answers.",
            action="Finish",
            objects=list(traj.answers),
            current_graph_state=[t.format() for t in state.current],
            action_history=list(state.history),
            perception=[t.format() for t in state.perception],
            subgraph=[t.format() for t in state.subgraph],
            state_text=state_text,
        )
    )

    if len(steps) > len(traj.steps):
        return traj

    return Trajectory(
        seed_id=traj.seed_id,
        question=traj.question,
        question_entities=list(traj.question_entities),
        answers=list(traj.answers),
        rollout_kind=traj.rollout_kind,
        steps=steps,
        predicted_answers=list(traj.answers),
        kept=True,
        drop_reason=None,
    )

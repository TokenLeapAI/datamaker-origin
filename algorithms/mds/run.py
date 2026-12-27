#!/usr/bin/env python3
"""MDS: multi-turn dialogue selection."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.mds import (
    entity_f1,
    entity_set,
    extract_qa_pairs,
    kmeans,
    mmr_select,
    normalize_dialog,
    paper_turn_entity_score,
    proportional_budget,
    trajectory_embedding,
    unroll_dialog,
)
from lib.parse import as_dict, extract_json
from common_lib.llm import make_client

logger = logging.getLogger(__name__)


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(file_handler)


def chat(client, *, prompt, name, model, temperature, max_tokens, reasoning, print_llm_io) -> str:
    last = None
    for attempt in range(1, 4):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"reasoning": {"effort": "none"}},
                timeout=90,
            )
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if not raw.strip() and getattr(resp, "reasoning", None):
            raw = str(resp.reasoning)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw
    raise RuntimeError(f"{name}: {last}")


def parse_turn(raw: str) -> dict | None:
    try:
        payload = as_dict(extract_json(raw))
    except Exception:  # noqa: BLE001
        return None
    style = payload.get("style_match_score", 0)
    try:
        style = int(style)
    except (TypeError, ValueError):
        style = 0
    style = max(0, min(2, style))
    q_entities = payload.get("q_entities", [])
    a_entities = payload.get("a_entities", [])
    return {
        "q_entities": q_entities if isinstance(q_entities, list) else [],
        "a_entities": a_entities if isinstance(a_entities, list) else [],
        "style_match_score": style,
        "style_comment": str(payload.get("style_comment", "")),
        "raw": raw,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    now = datetime.now(timezone.utc).isoformat()
    prompt = load_text_prompt(config.project_root, "local")

    logger.info("=== Stage 1: Load and normalize ===")
    raw_rows = load_jsonl(config.dialogues)
    write_jsonl(run_dir / "loaded.jsonl", raw_rows)
    dialogs = []
    dropped = 0
    for i, item in enumerate(raw_rows):
        norm = normalize_dialog(item, i)
        if norm is None:
            dropped += 1
            logger.info("drop dialogue %s: no user turn", item.get("conv_id", i))
            continue
        dialogs.append(norm)
    write_jsonl(run_dir / "normalized.jsonl", dialogs)
    logger.info("loaded=%d kept=%d dropped=%d", len(raw_rows), len(dialogs), dropped)

    logger.info("=== Stage 2: Trajectory embeddings and bins ===")
    vectors = []
    kept_dialogs = []
    for item in dialogs:
        vec = trajectory_embedding(item["dialog"])
        if vec is None:
            logger.info("skip embedding %s", item["conv_id"])
            continue
        vectors.append(vec)
        kept_dialogs.append(item)
    labels, centers = kmeans(vectors, config.n_clusters, config.seed)
    bin_rows = []
    cluster_indices: dict[int, list[int]] = defaultdict(list)
    for idx, item in enumerate(kept_dialogs):
        bin_id = int(labels[idx])
        item["bin_id"] = bin_id
        cluster_indices[bin_id].append(idx)
        bin_rows.append({"conv_id": item["conv_id"], "bin_id": bin_id})
        logger.info("bin %s -> %d", item["conv_id"], bin_id)
    write_json(run_dir / "embeddings.json", {"conv_ids": [d["conv_id"] for d in kept_dialogs], "vectors": vectors, "n_centers": len(centers)})
    write_jsonl(run_dir / "bins.jsonl", bin_rows)
    logger.info("embedded=%d bins=%s", len(kept_dialogs), {k: len(v) for k, v in cluster_indices.items()})

    logger.info("=== Stage 3: Global MMR candidates ===")
    selected_idx = []
    global_logs = []
    for bin_id, idx_list in cluster_indices.items():
        chosen = mmr_select(idx_list, vectors, config.retain_ratio, config.min_keep_per_cluster, config.lambda_mmr)
        global_logs.append({"bin_id": bin_id, "size": len(idx_list), "kept": len(chosen), "ids": [kept_dialogs[i]["conv_id"] for i in chosen]})
        logger.info("global bin=%s size=%d kept=%d ids=%s", bin_id, len(idx_list), len(chosen), [kept_dialogs[i]["conv_id"] for i in chosen])
        selected_idx.extend(chosen)
    selected_idx = sorted(set(selected_idx))
    candidates = [kept_dialogs[i] for i in selected_idx]
    write_jsonl(run_dir / "global_candidates.jsonl", candidates)
    write_json(run_dir / "global_selected_ids.json", [d["conv_id"] for d in candidates])
    write_jsonl(run_dir / "global_bins.jsonl", global_logs)
    logger.info("global candidates=%d", len(candidates))

    logger.info("=== Stage 4: Local turn scoring ===")
    turn_rows = []
    score_rows = []
    scores = {}
    for item in candidates:
        qa = extract_qa_pairs(item["dialog"])
        q_hist: set[str] = set()
        a_prev: set[str] = set()
        parsed_turns = []
        for t_idx, (question, answer) in enumerate(qa):
            raw = chat(
                client,
                prompt=fill(prompt, question=question, answer=answer),
                name=f"local:{item['conv_id']}:{t_idx}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            parsed = parse_turn(raw)
            if parsed is None:
                logger.info("parse fail %s turn=%d", item["conv_id"], t_idx)
                continue
            q_hist |= entity_set(parsed["q_entities"])
            paper_score = paper_turn_entity_score(parsed["a_entities"], q_hist, a_prev)
            f1 = entity_f1(parsed["q_entities"], parsed["a_entities"])
            parsed.update(
                {
                    "conv_id": item["conv_id"],
                    "bin_id": item["bin_id"],
                    "turn_idx": t_idx,
                    "paper_entt": paper_score,
                    "entity_f1": f1,
                    "question": question,
                    "answer": answer,
                }
            )
            parsed_turns.append(parsed)
            turn_rows.append(parsed)
            a_prev |= entity_set(parsed["a_entities"])
            logger.info(
                "score %s turn=%d style=%s paper=%.3f f1=%.3f",
                item["conv_id"],
                t_idx,
                parsed["style_match_score"],
                paper_score,
                f1,
            )
        if not parsed_turns:
            logger.info("no scored turns %s", item["conv_id"])
            continue
        n = len(parsed_turns)
        s_form = sum(t["style_match_score"] for t in parsed_turns) / n
        s_entity = sum(t["paper_entt"] for t in parsed_turns) / n
        s_f1 = sum(t["entity_f1"] for t in parsed_turns) / n
        rec = {
            "conv_id": item["conv_id"],
            "bin_id": item["bin_id"],
            "n_turns": n,
            "s_form": s_form,
            "s_entity": s_entity,
            "s_entity_f1": s_f1,
            "local_score": 0.5 * (s_form / 2.0) + 0.5 * s_f1,
        }
        scores[item["conv_id"]] = rec
        score_rows.append(rec)
        logger.info("dialog %s s_form=%.3f s_entity=%.3f", item["conv_id"], s_form, s_entity)
    write_jsonl(run_dir / "local_turns.jsonl", turn_rows)
    write_jsonl(run_dir / "local_scores.jsonl", score_rows)

    logger.info("=== Stage 5: Form filter and budgeted keep ===")
    original_sizes = {bin_id: len(idxs) for bin_id, idxs in cluster_indices.items()}
    mk = proportional_budget(config.budget, original_sizes)
    logger.info("bin budgets=%s original_sizes=%s", mk, original_sizes)
    decisions = []
    by_bin: dict[int, list[dict]] = defaultdict(list)
    cand_by_id = {d["conv_id"]: d for d in candidates}
    for item in candidates:
        rec = scores.get(item["conv_id"])
        if rec is None:
            decisions.append({"conv_id": item["conv_id"], "keep": False, "reason": "unscored"})
            continue
        if rec["s_form"] < config.tau_form:
            decisions.append({"conv_id": item["conv_id"], "keep": False, "reason": "form", "s_form": rec["s_form"]})
            logger.info("drop %s form=%.3f", item["conv_id"], rec["s_form"])
            continue
        decisions.append({"conv_id": item["conv_id"], "keep": True, "reason": "form_pass", "s_form": rec["s_form"], "s_entity": rec["s_entity"]})
        by_bin[item["bin_id"]].append(item)
    selected = []
    for bin_id, items in by_bin.items():
        ranked = sorted(items, key=lambda d: scores[d["conv_id"]]["s_entity"], reverse=True)
        take = mk.get(bin_id, 0)
        chosen = ranked[:take]
        logger.info("local bin=%s eligible=%d take=%d ids=%s", bin_id, len(ranked), take, [d["conv_id"] for d in chosen])
        selected.extend(chosen)
    if len(selected) > config.budget:
        selected = sorted(selected, key=lambda d: scores[d["conv_id"]]["s_entity"], reverse=True)[: config.budget]
    final_rows = []
    for item in selected:
        rec = dict(cand_by_id[item["conv_id"]])
        rec["local_scores"] = scores[item["conv_id"]]
        rec["model"] = config.model
        rec["generated_at"] = now
        final_rows.append(rec)
        decisions.append({"conv_id": item["conv_id"], "keep": True, "reason": "budget", "s_entity": scores[item["conv_id"]]["s_entity"]})
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    logger.info("final=%d", len(final_rows))

    logger.info("=== Stage 6: Unroll ===")
    unrolled = []
    for item in final_rows:
        unrolled.extend(unroll_dialog(item))
    write_jsonl(run_dir / "unrolled.jsonl", unrolled)
    logger.info("unrolled=%d", len(unrolled))

    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(raw_rows),
            "normalized": len(dialogs),
            "embedded": len(kept_dialogs),
            "global_candidates": len(candidates),
            "scored": len(score_rows),
            "final": len(final_rows),
            "unrolled": len(unrolled),
            "model": config.model,
            "n_clusters": config.n_clusters,
            "budget": config.budget,
            "artifacts": [
                "loaded.jsonl",
                "normalized.jsonl",
                "embeddings.json",
                "bins.jsonl",
                "global_candidates.jsonl",
                "global_selected_ids.json",
                "global_bins.jsonl",
                "local_turns.jsonl",
                "local_scores.jsonl",
                "filter_decisions.jsonl",
                "final.jsonl",
                "unrolled.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())

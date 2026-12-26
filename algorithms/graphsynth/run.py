#!/usr/bin/env python3
"""GraphSynth: factor-graph subspace sampling and verified JSON synthesis."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.graph import build_factor_graph, two_hop_entities
from lib.io_utils import fill, load_json, load_text_prompt, write_json, write_jsonl
from lib.sample import mh_sample, selected_attrs
from lib.verify import PrefixTrie, extract_json_object, schema_ok, verify_record
from common_lib.llm import make_client

logger = logging.getLogger(__name__)


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(file_handler)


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


def facts_text(kg: dict, allowed: set[str]) -> str:
    lines = []
    for h, r, t in kg.get("triples", []):
        if h in allowed and t in allowed:
            lines.append(f"- ({h}, {r}, {t})")
    return "\n".join(lines) or "- none"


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
    rng = random.Random(config.random_seed)
    prompt_tmpl = load_text_prompt(config.project_root, "generate")

    logger.info("=== Stage 1: Load KG + schema ===")
    kg = load_json(config.kg)
    schema = load_json(config.schema)
    write_json(run_dir / "loaded_kg.json", kg)
    write_json(run_dir / "loaded_schema.json", schema)
    logger.info("entities=%d triples=%d", len(kg.get("entities", [])), len(kg.get("triples", [])))

    logger.info("=== Stage 2: Build factor graph ===")
    graph = build_factor_graph(kg, config.beta)
    write_json(run_dir / "factor_graph.json", graph)
    logger.info("attributes=%d pmi_edges=%d", len(graph["attributes"]), len(graph["pmi"]))

    logger.info("=== Stage 3: MH subspace sampling ===")
    subspaces = []
    for i in range(config.n_samples):
        state, trace = mh_sample(
            graph,
            steps=config.mh_steps,
            temperature=config.sample_temp,
            gamma=config.gamma,
            rng=rng,
        )
        attrs = selected_attrs(state)
        rec = {"id": f"z{i}", "attributes": attrs, "trace": trace}
        subspaces.append(rec)
        logger.info("subspace %s attrs=%s", rec["id"], attrs)
    write_jsonl(run_dir / "sampled_subspaces.jsonl", subspaces)

    logger.info("=== Stage 4: Compile constraints ===")
    compiled = []
    for rec in subspaces:
        allowed = two_hop_entities(kg, rec["attributes"])
        item = {"id": rec["id"], "attributes": rec["attributes"], "allowed_entities": allowed}
        compiled.append(item)
        logger.info("compile %s allowed=%d", rec["id"], len(allowed))
    write_jsonl(run_dir / "compiled_constraints.jsonl", compiled)

    logger.info("=== Stage 5-6: Generate + verify ===")
    generated, decisions, final = [], [], []
    now = datetime.now(timezone.utc).isoformat()
    schema_text = json.dumps(schema, ensure_ascii=False)
    for item in compiled:
        allowed = list(item["allowed_entities"])
        blacklist: list[str] = []
        accepted = None
        for attempt in range(config.max_resample + 1):
            usable = [e for e in allowed if e not in blacklist]
            prompt = fill(
                prompt_tmpl,
                attributes=", ".join(item["attributes"]),
                entities=", ".join(usable),
                facts=facts_text(kg, set(usable)),
                schema=schema_text,
            )
            if blacklist:
                prompt += "\nBlacklisted values from prior rollback: " + ", ".join(blacklist)
            if attempt:
                prompt += "\nPrevious output failed verification. Use only sampled attributes and allowed entities."
            raw = chat(
                client,
                prompt=prompt,
                name=f"generate_{item['id']}_{attempt}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            parsed = extract_json_object(raw)
            gen_rec = {"id": item["id"], "attempt": attempt, "raw": raw, "parsed": parsed}
            generated.append(gen_rec)
            if not parsed:
                decisions.append({"id": item["id"], "attempt": attempt, "ok": False, "reason": "json_parse"})
                logger.warning("parse fail %s attempt %d", item["id"], attempt)
                continue
            ok_schema, schema_reason = schema_ok(parsed, schema)
            trie = PrefixTrie(usable)
            verdict = verify_record(parsed, kg, set(usable), trie)
            verdict.update({"id": item["id"], "attempt": attempt, "schema_ok": ok_schema, "schema_reason": schema_reason})
            decisions.append(verdict)
            logger.info(
                "verify %s attempt %d schema=%s ok=%s rollback=%s",
                item["id"],
                attempt,
                ok_schema,
                verdict["ok"] and ok_schema,
                verdict["rollback"],
            )
            if ok_schema and verdict["ok"]:
                accepted = parsed
                break
            blacklist.extend(verdict.get("blacklist") or [])
            for decision in verdict.get("decisions") or []:
                if decision.get("reason") == "unknown_attribute":
                    blacklist.extend(decision.get("hits") or [])
        if accepted:
            final.append(
                {
                    "id": item["id"],
                    "subspace": item["attributes"],
                    "record": accepted,
                    "model": config.model,
                    "generated_at": now,
                }
            )
    write_jsonl(run_dir / "generated_raw.jsonl", generated)
    write_jsonl(run_dir / "verify_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final)
    summary = {
        "n_samples": config.n_samples,
        "n_generated_attempts": len(generated),
        "n_final": len(final),
        "model": config.model,
        "artifacts": [
            "loaded_kg.json",
            "factor_graph.json",
            "sampled_subspaces.jsonl",
            "compiled_constraints.jsonl",
            "generated_raw.jsonl",
            "verify_decisions.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("=== Done: final=%d run_dir=%s ===", len(final), run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

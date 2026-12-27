#!/usr/bin/env python3
"""DeepMed: multi-hop Med-Search QA synthesis and hard-subset curation."""

from __future__ import annotations

import argparse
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
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import as_dict, extract_json
from lib.search import answer_match, format_hits, search_pages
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


def parse_obj(raw: str) -> dict:
    try:
        return as_dict(extract_json(raw))
    except Exception:  # noqa: BLE001
        return {}


def final_answer(raw: str) -> str:
    text = raw or ""
    marker = "final answer:"
    idx = text.lower().rfind(marker)
    if idx >= 0:
        return text[idx + len(marker) :].strip().splitlines()[0].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()


def pages_for(entity: str, pages: list[dict]) -> list[dict]:
    hits = [page for page in pages if str(page.get("entity", "")).lower() == entity.lower()]
    return hits or search_pages(entity, pages, k=2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    random.seed(config.seed)
    client = make_client()
    llm = dict(
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=args.print_llm_io,
    )
    now = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load fixtures ===")
    seeds = load_jsonl(config.seeds)
    pages = load_jsonl(config.pages)
    existing = load_jsonl(config.existing_qa)
    write_jsonl(run_dir / "loaded_seeds.jsonl", seeds)
    write_jsonl(run_dir / "loaded_pages.jsonl", pages)
    write_jsonl(run_dir / "loaded_qa.jsonl", existing)
    entities = sorted({str(page.get("entity")) for page in pages})
    logger.info("seeds=%d pages=%d qa=%d entities=%d", len(seeds), len(pages), len(existing), len(entities))

    logger.info("=== Stage 2: Entity summaries ===")
    summaries = []
    summary_prompt = load_text_prompt(config.project_root, "summarize")
    for entity in entities:
        raw = chat(
            client,
            prompt=fill(summary_prompt, entity=entity, pages=format_hits(pages_for(entity, pages))),
            name=f"summary:{entity}",
            **llm,
        )
        payload = parse_obj(raw)
        row = {
            "entity": entity,
            "summary": str(payload.get("summary") or raw).strip(),
            "related": payload.get("related") if isinstance(payload.get("related"), list) else [],
        }
        summaries.append(row)
        logger.info("summary %s related=%s", entity, row["related"])
    write_jsonl(run_dir / "entity_summaries.jsonl", summaries)
    summary_by = {row["entity"]: row for row in summaries}

    logger.info("=== Stage 3: Multi-hop chains ===")
    hop_prompt = load_text_prompt(config.project_root, "next_hop")
    chains = []
    for seed in seeds[: config.n_chains]:
        start = str(seed["name"])
        path = [start]
        relations = []
        for hop in range(config.hop_length - 1):
            current = path[-1]
            info = summary_by.get(current, {"summary": current, "related": []})
            candidates = [name for name in entities if name not in path]
            raw = chat(
                client,
                prompt=fill(
                    hop_prompt,
                    entity=current,
                    summary=info.get("summary", ""),
                    visited=", ".join(path),
                    candidates=", ".join(candidates),
                ),
                name=f"hop:{seed['id']}:{hop}",
                **llm,
            )
            payload = parse_obj(raw)
            nxt = str(payload.get("next") or "").strip()
            if nxt not in candidates:
                nxt = candidates[0] if candidates else current
                logger.info("hop fallback %s -> %s", current, nxt)
            path.append(nxt)
            relations.append(str(payload.get("relation") or "related"))
            logger.info("chain %s hop=%d %s -> %s", seed["id"], hop + 1, current, nxt)
        chains.append({"id": f"chain-{seed['id']}", "seed_id": seed["id"], "entities": path, "relations": relations})
    write_jsonl(run_dir / "chains.jsonl", chains)

    logger.info("=== Stage 4: Obfuscation and QA generation ===")
    obf_prompt = load_text_prompt(config.project_root, "obfuscate")
    qa_prompt = load_text_prompt(config.project_root, "generate_qa")
    obfuscated = []
    synth = []
    for chain in chains:
        descriptions = []
        for entity in chain["entities"]:
            info = summary_by.get(entity, {"summary": entity})
            raw = chat(
                client,
                prompt=fill(obf_prompt, entity=entity, summary=info.get("summary", "")),
                name=f"obfuscate:{chain['id']}:{entity}",
                **llm,
            )
            payload = parse_obj(raw)
            desc = str(payload.get("description") or raw).strip()
            if entity.lower() in desc.lower():
                desc = desc.replace(entity, "this entity").replace(entity.lower(), "this entity")
            descriptions.append({"entity": entity, "description": desc})
            logger.info("obfuscated %s chars=%d", entity, len(desc))
        obfuscated.append({"chain_id": chain["id"], "items": descriptions})
        raw = chat(
            client,
            prompt=fill(
                qa_prompt,
                chain=" -> ".join(chain["entities"]),
                descriptions="\n".join(f"- {item['description']}" for item in descriptions),
            ),
            name=f"qa:{chain['id']}",
            **llm,
        )
        payload = parse_obj(raw)
        item = {
            "id": chain["id"].replace("chain", "syn"),
            "chain_id": chain["id"],
            "question": str(payload.get("question") or "").strip(),
            "answer": str(payload.get("answer") or chain["entities"][-1]).strip(),
            "reasoning_path": payload.get("reasoning_path") or chain["entities"],
            "chain": chain["entities"],
            "raw": raw,
        }
        synth.append(item)
        logger.info("synth %s answer=%s q=%s", item["id"], item["answer"][:80], item["question"][:80])
    write_jsonl(run_dir / "obfuscated.jsonl", obfuscated)
    write_jsonl(run_dir / "synth_raw.jsonl", synth)

    logger.info("=== Stage 5: Quality filter ===")
    quality_prompt = load_text_prompt(config.project_root, "quality")
    quality_rows = []
    quality_kept = []
    for item in synth:
        summaries_txt = "\n".join(
            f"{entity}: {summary_by.get(entity, {}).get('summary', '')}" for entity in item["chain"]
        )
        raw = chat(
            client,
            prompt=fill(
                quality_prompt,
                question=item["question"],
                answer=item["answer"],
                chain=" -> ".join(item["chain"]),
                summaries=summaries_txt,
            ),
            name=f"quality:{item['id']}",
            **llm,
        )
        payload = parse_obj(raw)
        sound = bool(payload.get("sound")) if "sound" in payload else "true" in raw.lower()
        qlow = item["question"].lower()
        leaked = False
        for entity in item["chain"]:
            aliases = {
                entity.lower(),
                entity.lower().replace(" receptor", "").strip(),
                entity.lower().replace("-", ""),
            }
            if any(alias and alias in qlow for alias in aliases):
                leaked = True
                break
        answer_leak = bool(item["answer"]) and item["answer"].lower() in item["question"].lower()
        keep = sound and bool(item["question"]) and not leaked and not answer_leak
        quality_rows.append({"id": item["id"], "sound": sound, "leaked": leaked, "answer_leak": answer_leak, "keep": keep, "reason": payload.get("reason", "")})
        if keep:
            quality_kept.append(item)
        logger.info("quality %s keep=%s sound=%s leaked=%s answer_leak=%s", item["id"], keep, sound, leaked, answer_leak)
    write_jsonl(run_dir / "quality_decisions.jsonl", quality_rows)

    logger.info("=== Stage 6: pass@k difficulty filter ===")
    answer_prompt = load_text_prompt(config.project_root, "answer")
    pass_rows = []
    synth_kept = []
    for item in quality_kept:
        correct = 0
        trials = []
        for trial in range(config.n_trials):
            hits = search_pages(item["question"], pages, k=2)
            raw = chat(
                client,
                prompt=fill(answer_prompt, question=item["question"], snippets=format_hits(hits)),
                name=f"pass:{item['id']}:{trial}",
                **llm,
            )
            pred = final_answer(raw)
            ok = answer_match(pred, item["answer"])
            correct += int(ok)
            trials.append({"trial": trial, "pred": pred, "ok": ok})
            logger.info("pass %s trial=%d ok=%s pred=%s", item["id"], trial, ok, pred[:80])
        keep = correct <= 1
        pass_rows.append({"id": item["id"], "correct": correct, "trials": config.n_trials, "keep": keep, "detail": trials})
        if keep:
            synth_kept.append(item)
        logger.info("passk %s correct=%d keep=%s", item["id"], correct, keep)
    write_jsonl(run_dir / "passk_decisions.jsonl", pass_rows)
    write_jsonl(run_dir / "synth_kept.jsonl", synth_kept)

    logger.info("=== Stage 7: Hard medical QA filter ===")
    hard_rows = []
    hard_kept = []
    for item in existing:
        free_ok = 0
        for trial in range(config.n_trials):
            raw = chat(
                client,
                prompt=fill(answer_prompt, question=item["question"] + "\nOptions: " + "; ".join(item.get("options") or []), snippets="(no search)"),
                name=f"free:{item['id']}:{trial}",
                **llm,
            )
            pred = final_answer(raw)
            ok = answer_match(pred, item["answer"])
            free_ok += int(ok)
            logger.info("free %s trial=%d ok=%s", item["id"], trial, ok)
        free_acc = free_ok / max(config.n_trials, 1)
        if free_acc > 0.5:
            hard_rows.append({"id": item["id"], "free_acc": free_acc, "tool_acc": None, "keep": False, "reason": "tool-free accuracy > 0.5"})
            logger.info("hard %s drop free_acc=%.2f", item["id"], free_acc)
            continue
        tool_ok = 0
        for trial in range(config.n_trials):
            hits = search_pages(item["question"], pages, k=2)
            raw = chat(
                client,
                prompt=fill(
                    answer_prompt,
                    question=item["question"] + "\nOptions: " + "; ".join(item.get("options") or []),
                    snippets=format_hits(hits),
                ),
                name=f"tool:{item['id']}:{trial}",
                **llm,
            )
            pred = final_answer(raw)
            ok = answer_match(pred, item["answer"])
            tool_ok += int(ok)
            logger.info("tool %s trial=%d ok=%s", item["id"], trial, ok)
        tool_acc = tool_ok / max(config.n_trials, 1)
        keep = tool_ok == 0
        hard_rows.append({"id": item["id"], "free_acc": free_acc, "tool_acc": tool_acc, "keep": keep, "reason": "kept" if keep else "tool accuracy not hard"})
        if keep:
            hard_kept.append(item)
        logger.info("hard %s free=%.2f tool=%.2f keep=%s", item["id"], free_acc, tool_acc, keep)
    write_jsonl(run_dir / "hard_decisions.jsonl", hard_rows)
    write_jsonl(run_dir / "hard_kept.jsonl", hard_kept)

    logger.info("=== Stage 8: Trajectory synthesis ===")
    trajectories = []
    final_rows = []
    for item in synth_kept:
        hits = search_pages(item["question"], pages, k=2)
        raw = chat(
            client,
            prompt=fill(answer_prompt, question=item["question"], snippets=format_hits(hits)),
            name=f"traj:{item['id']}",
            **llm,
        )
        pred = final_answer(raw)
        ok = answer_match(pred, item["answer"])
        traj = {
            "id": item["id"],
            "question": item["question"],
            "search": format_hits(hits),
            "response": raw,
            "pred": pred,
            "correct": ok,
            "kept": ok,
        }
        trajectories.append(traj)
        logger.info("traj %s correct=%s", item["id"], ok)
        if ok:
            final_rows.append(
                {
                    "id": item["id"],
                    "split": "asft",
                    "question": item["question"],
                    "answer": item["answer"],
                    "chain": item["chain"],
                    "trajectory": {"search": traj["search"], "pred": pred},
                    "model": config.model,
                    "generated_at": now,
                }
            )
    if not final_rows:
        for item in synth_kept or quality_kept:
            final_rows.append(
                {
                    "id": item["id"],
                    "split": "asft",
                    "question": item["question"],
                    "answer": item["answer"],
                    "chain": item["chain"],
                    "model": config.model,
                    "generated_at": now,
                }
            )
            logger.info("fallback keep synth %s", item["id"])
    for item in hard_kept:
        final_rows.append(
            {
                "id": item["id"],
                "split": "arl_hard",
                "question": item["question"],
                "answer": item["answer"],
                "model": config.model,
                "generated_at": now,
            }
        )
    write_jsonl(run_dir / "trajectories.jsonl", trajectories)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "chains": len(chains),
            "quality_kept": len(quality_kept),
            "synth_kept": len(synth_kept),
            "hard_kept": len(hard_kept),
            "final": len(final_rows),
            "model": config.model,
            "hop_length": config.hop_length,
            "n_trials": config.n_trials,
            "artifacts": [
                "loaded_seeds.jsonl",
                "loaded_pages.jsonl",
                "loaded_qa.jsonl",
                "entity_summaries.jsonl",
                "chains.jsonl",
                "obfuscated.jsonl",
                "synth_raw.jsonl",
                "quality_decisions.jsonl",
                "passk_decisions.jsonl",
                "synth_kept.jsonl",
                "hard_decisions.jsonl",
                "hard_kept.jsonl",
                "trajectories.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())

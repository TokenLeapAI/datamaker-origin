#!/usr/bin/env python3
"""RSDA: Potential-Entropy stratification + mark-driven renovation of stale SFT data."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.metrics import (
    component_alignment,
    median,
    minmax_norm,
    percentile,
    strategy_mark,
)
from lib.parse import parse_eval, parse_sample_json
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
_ATTEMPTS = 2

REWRITE_PROMPTS = {
    ("ins", 1): "ins_positive",
    ("inp", 1): "inp_story",
    ("inp", 2): "inp_domain",
    ("out", 0): "out_cot",
    ("out", 1): "out_diverse",
    ("out", 2): "out_dense",
    ("out", 3): "out_semantic",
}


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
    extra_body = None
    if reasoning:
        extra_body = {"reasoning": {"effort": str(reasoning)}}
    for attempt in range(1, _ATTEMPTS + 1):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw
    raise RuntimeError(f"{name}: {last}")


def sample_payload(row: dict) -> dict:
    return {
        "id": row.get("id"),
        "instruction": row.get("instruction", ""),
        "input": row.get("input", ""),
        "output": row.get("output", ""),
    }


def apply_rewrites(client, config, row: dict, mark: dict, print_llm_io: bool) -> dict:
    current = sample_payload(row)
    input_changed = False
    if mark["ins"]:
        prompt_name = REWRITE_PROMPTS[("ins", mark["ins"])]
        prompt = fill(load_text_prompt(config.project_root, prompt_name), sample_json=json.dumps(current, ensure_ascii=False))
        raw = chat(client, prompt=prompt, name=prompt_name, model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=print_llm_io)
        current = parse_sample_json(raw, current)
    if mark["inp"]:
        prompt_name = REWRITE_PROMPTS[("inp", mark["inp"])]
        prompt = fill(load_text_prompt(config.project_root, prompt_name), sample_json=json.dumps(current, ensure_ascii=False))
        raw = chat(client, prompt=prompt, name=prompt_name, model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=print_llm_io)
        rewritten = parse_sample_json(raw, current)
        input_changed = rewritten.get("input") != current.get("input")
        current = rewritten
    # Output always has a baseline rewrite (Explicit Reasoning) unless a stronger mark is set.
    out_prompt = REWRITE_PROMPTS[("out", mark["out"])]
    prompt = fill(load_text_prompt(config.project_root, out_prompt), sample_json=json.dumps(current, ensure_ascii=False))
    raw = chat(client, prompt=prompt, name=out_prompt, model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=print_llm_io)
    current = parse_sample_json(raw, current)
    if input_changed and mark["inp"] != 2:
        prompt = fill(load_text_prompt(config.project_root, "out_recompute"), sample_json=json.dumps(current, ensure_ascii=False))
        raw = chat(client, prompt=prompt, name="out_recompute", model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=print_llm_io)
        current = parse_sample_json(raw, current)
    current["id"] = row.get("id")
    return current


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()

    logger.info("=== Stage 1: Load ===")
    rows = load_jsonl(config.samples)
    write_jsonl(run_dir / "loaded.jsonl", rows)
    logger.info("loaded=%d", len(rows))

    logger.info("=== Stage 2: Single-pass evaluation ===")
    eval_prompt = load_text_prompt(config.project_root, "evaluate")
    eval_rows = []
    for index, row in enumerate(rows, start=1):
        payload = sample_payload(row)
        prompt = fill(eval_prompt, sample_json=json.dumps(payload, ensure_ascii=False))
        try:
            raw = chat(
                client,
                prompt=prompt,
                name="evaluate",
                model=config.model,
                temperature=0.0,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            parsed = parse_eval(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%d/%d] eval failed id=%s: %s", index, len(rows), row.get("id"), exc)
            parsed = None
        if not parsed:
            logger.warning("[%d/%d] unparsed eval id=%s; mark discard", index, len(rows), row.get("id"))
            eval_rows.append({"id": row.get("id"), "ok": False, "hpred": 1.0, "scores": {}})
            continue
        logger.info(
            "[%d/%d] id=%s hpred=%.3f ins=%.2f inp=%.2f out=%.2f",
            index,
            len(rows),
            row.get("id"),
            parsed["hpred"],
            component_alignment(parsed["scores"], "ins"),
            component_alignment(parsed["scores"], "inp"),
            component_alignment(parsed["scores"], "out"),
        )
        eval_rows.append({"id": row.get("id"), "ok": True, **parsed})
    write_jsonl(run_dir / "eval_scores.jsonl", eval_rows)

    logger.info("=== Stage 3: Potential Entropy + stratification ===")
    by_id = {row["id"]: row for row in rows}
    scored = []
    for item in eval_rows:
        src = by_id[item["id"]]
        scores = item.get("scores") or {}
        phi = {
            "ins": 0.0 if not str(src.get("instruction", "")).strip() else 1.0,
            "inp": 0.0 if not str(src.get("input", "")).strip() else 1.0,
            "out": 0.0 if not str(src.get("output", "")).strip() else 1.0,
        }
        s_ins = component_alignment(scores, "ins") if item.get("ok") else 0.0
        s_inp = component_alignment(scores, "inp") if item.get("ok") else 0.0
        s_out = component_alignment(scores, "out") if item.get("ok") else 0.0
        sgap = (
            config.gamma_ins * phi["ins"] * (1.0 - s_ins)
            + config.gamma_inp * phi["inp"] * (1.0 - s_inp)
            + config.gamma_out * phi["out"] * (1.0 - s_out)
        )
        quality = s_ins + s_inp + s_out
        scored.append(
            {
                "id": item["id"],
                "ok": item.get("ok", False),
                "hpred": float(item.get("hpred", 1.0)),
                "sgap": sgap,
                "q": quality,
                "s_ins": s_ins,
                "s_inp": s_inp,
                "s_out": s_out,
                "phi": phi,
                "scores": scores,
            }
        )

    h_norm = minmax_norm([row["hpred"] for row in scored])
    g_norm = minmax_norm([row["sgap"] for row in scored])
    for row, hn, gn in zip(scored, h_norm, g_norm):
        row["hpred_n"] = hn
        row["sgap_n"] = gn
        row["epot"] = config.alpha * hn + config.beta * gn
    write_jsonl(run_dir / "entropy.jsonl", scored)

    epots = [row["epot"] for row in scored]
    tau = percentile(epots, config.tau_percentile)
    tau1 = percentile(epots, config.tau1_percentile)
    retain_q = [row["q"] for row in scored if row["epot"] < tau1]
    tau2 = median(retain_q) if retain_q else median([row["q"] for row in scored])
    logger.info("tau=%.4f tau1=%.4f tau2=%.4f", tau, tau1, tau2)

    stratify = []
    renovate, reserved, discarded = [], [], []
    for row in scored:
        src = by_id[row["id"]]
        if not row["ok"]:
            stream = "discard"
        elif tau1 <= row["epot"] < tau:
            stream = "renovate"
        elif row["epot"] < tau1 and row["q"] >= tau2:
            stream = "reserve"
        else:
            stream = "discard"
        rec = {**sample_payload(src), "stream": stream, "epot": row["epot"], "q": row["q"], "sgap": row["sgap"], "hpred": row["hpred"]}
        stratify.append(rec)
        if stream == "renovate":
            renovate.append((src, row))
        elif stream == "reserve":
            reserved.append({**sample_payload(src), "stream": "reserve", "epot": row["epot"]})
        else:
            discarded.append({**sample_payload(src), "stream": "discard", "epot": row["epot"]})
        logger.info("id=%s stream=%s epot=%.3f q=%.3f", row["id"], stream, row["epot"], row["q"])
    write_jsonl(run_dir / "stratify.jsonl", stratify)
    write_jsonl(run_dir / "reserved.jsonl", reserved)
    write_jsonl(run_dir / "discarded.jsonl", discarded)
    logger.info("renovate=%d reserve=%d discard=%d", len(renovate), len(reserved), len(discarded))

    logger.info("=== Stage 4: Mark-driven renovation ===")
    deltas = {"ins": config.delta_ins, "inp": config.delta_inp, "out": config.delta_out}
    marks = []
    renovated = []
    to_run = renovate[: max(0, config.max_renovate)]
    skipped = renovate[config.max_renovate :]
    for src, meta in skipped:
        logger.info("skip renovation id=%s (max_renovate=%d)", src.get("id"), config.max_renovate)
        discarded.append({**sample_payload(src), "stream": "skipped_renovate", "epot": meta["epot"]})
    for src, meta in to_run:
        mark = strategy_mark(meta["scores"], deltas)
        # If input is rewritten, output must be recomputed (Algorithm 2 note).
        if mark["inp"] and mark["out"] == 0:
            mark["out"] = 0  # Explicit Reasoning baseline still applied
        marks.append({"id": src.get("id"), "mark": mark, "epot": meta["epot"]})
        logger.info("id=%s mark=%s", src.get("id"), mark)
        try:
            rewritten = apply_rewrites(client, config, src, mark, args.print_llm_io)
            rewritten["stream"] = "renovate"
            rewritten["mark"] = mark
            rewritten["epot"] = meta["epot"]
            rewritten["generated_at"] = datetime.now(timezone.utc).isoformat()
            rewritten["model"] = config.model
            renovated.append(rewritten)
        except Exception as exc:  # noqa: BLE001
            logger.warning("renovation failed id=%s: %s; keep original in discard", src.get("id"), exc)
            discarded.append({**sample_payload(src), "stream": "renovate_failed", "epot": meta["epot"]})
    write_jsonl(run_dir / "marks.jsonl", marks)
    write_jsonl(run_dir / "renovated.jsonl", renovated)
    write_jsonl(run_dir / "discarded.jsonl", discarded)

    logger.info("=== Stage 5: Corpus integration ===")
    final = renovated + reserved
    write_jsonl(run_dir / "final.jsonl", final)
    summary = {
        "loaded": len(rows),
        "evaluated_ok": sum(1 for row in eval_rows if row.get("ok")),
        "renovate": len(renovate),
        "renovated": len(renovated),
        "reserve": len(reserved),
        "discard": len(discarded),
        "final": len(final),
        "tau": tau,
        "tau1": tau1,
        "tau2": tau2,
        "alpha": config.alpha,
        "beta": config.beta,
        "model": config.model,
        "artifacts": [
            "loaded.jsonl",
            "eval_scores.jsonl",
            "entropy.jsonl",
            "stratify.jsonl",
            "reserved.jsonl",
            "discarded.jsonl",
            "marks.jsonl",
            "renovated.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("final=%d run_dir=%s", len(final), run_dir)
    if not final:
        logger.error("empty final corpus")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

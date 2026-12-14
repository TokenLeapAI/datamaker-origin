"""Domain few-shot sampling (upstream FewShotExampleSampler, light fixtures)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from lib.domains import ALL_DOMAINS, DOMAIN_FEWSHOT_FILES
from lib.io_utils import fill_prompt_template


class FewShotLibrary:
    def __init__(self, fewshot_dir: Path, example_template: str) -> None:
        self.example_template = example_template
        self.example_data: dict[str, list[dict]] = {}
        for domain in ALL_DOMAINS:
            path = fewshot_dir / DOMAIN_FEWSHOT_FILES[domain]
            if not path.exists():
                raise FileNotFoundError(f"Few-shot library missing: {path}")
            rows: list[dict] = []
            for line_no, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_no} of {path}: {exc}"
                    ) from exc
                for key in (
                    "original_material",
                    "persona",
                    "question",
                    "answer",
                ):
                    if key not in row or not isinstance(row[key], str) or not row[key].strip():
                        raise ValueError(
                            f"Line {line_no} of {path}: missing non-empty '{key}'"
                        )
                rows.append(
                    {
                        "original_material": row["original_material"].strip(),
                        "persona": row["persona"].strip(),
                        "question": row["question"].strip(),
                        "answer": row["answer"].strip(),
                        "domain": row.get("domain", domain),
                    }
                )
            if not rows:
                raise ValueError(f"No few-shot examples in {path}")
            self.example_data[domain] = rows

    def sample(self, n: int, domain: str, *, rng: random.Random) -> list[dict]:
        if domain not in self.example_data:
            raise ValueError(f"No few-shot library for domain {domain}")
        pool = self.example_data[domain]
        if n < 1:
            raise ValueError("num_fewshot must be >= 1")
        if n >= len(pool):
            # With tiny fixtures, allow sampling with replacement when n > pool.
            return [dict(pool[rng.randrange(len(pool))]) for _ in range(n)]
        return [dict(x) for x in rng.sample(pool, n)]

    def format_examples(self, examples: list[dict]) -> str:
        parts = ["\n[BEGIN OF EXAMPLES]\n"]
        for i, example in enumerate(examples):
            parts.append(f"Example {i}:\n")
            parts.append(
                fill_prompt_template(
                    self.example_template,
                    original_material=example["original_material"],
                    persona=example["persona"],
                    question=example["question"],
                    answer=example["answer"],
                )
            )
            parts.append("\n")
        parts.append("[END OF EXAMPLES]\n\n")
        return "".join(parts)

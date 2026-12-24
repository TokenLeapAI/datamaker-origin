from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    visits: Path
    codes: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    alpha: float
    min_support: int
    max_p_value: float
    min_pmi: float
    min_confidence: int
    max_pairs: int
    target_words: int
    domain_desc: str
    run_dir: Path | None = None


def load_config(path: Path) -> Config:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config_dir = path.parent

    def resolve(value: str) -> Path:
        item = Path(value)
        return item if item.is_absolute() else (config_dir / item).resolve()

    return Config(
        project_root=config_dir.parent.parent,
        visits=resolve(raw["visits"]),
        codes=resolve(raw["codes"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 1024)),
        reasoning=str(raw.get("reasoning", "none")),
        alpha=float(raw.get("alpha", 0.01)),
        min_support=int(raw.get("min_support", 2)),
        max_p_value=float(raw.get("max_p_value", 1.0)),
        min_pmi=float(raw.get("min_pmi", 0.0)),
        min_confidence=int(raw.get("min_confidence", 50)),
        max_pairs=int(raw.get("max_pairs", 4)),
        target_words=int(raw.get("target_words", 80)),
        domain_desc=str(raw.get("domain_desc", "ICU+inpatient EHR; visit = one hospitalization")),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config

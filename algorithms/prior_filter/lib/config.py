from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class PriorFilterConfig:
    project_root: Path
    documents: Path
    output_dir: Path
    scores_output: Path
    kept_output: Path
    filtered_output: Path
    run_log: Path
    retain_ratio: float
    prior_mode: str
    tokenizer: str
    subsample_ratio: float
    min_tokens: int
    run_dir: Path | None = None

def load_config(path: Path) -> PriorFilterConfig:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text())
    cfg_dir = path.parent
    project_root = cfg_dir.parent.parent
    def resolve(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (cfg_dir / pp).resolve()
    documents = resolve(raw["documents"])
    output_dir = resolve(raw["output_dir"])
    return PriorFilterConfig(
        project_root=project_root,
        documents=documents,
        output_dir=output_dir,
        scores_output=Path(raw["scores_output"]),
        kept_output=Path(raw["kept_output"]),
        filtered_output=Path(raw["filtered_output"]),
        run_log=Path(raw["run_log"]),
        retain_ratio=float(raw.get("retain_ratio", 0.5)),
        prior_mode=str(raw.get("prior_mode", "tf")),
        tokenizer=str(raw.get("tokenizer", "whitespace")),
        subsample_ratio=float(raw.get("subsample_ratio", 1.0)),
        min_tokens=int(raw.get("min_tokens", 5)),
    )

def bind_run_output_dir(config: PriorFilterConfig, run_dir: Path) -> PriorFilterConfig:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.scores_output = run_dir / config.scores_output.name
    config.kept_output = run_dir / config.kept_output.name
    config.filtered_output = run_dir / config.filtered_output.name
    config.run_log = run_dir / config.run_log.name
    return config

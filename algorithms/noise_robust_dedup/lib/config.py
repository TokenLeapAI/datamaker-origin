from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class Config:
    project_root: Path
    documents: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    bi_threshold: float
    rerank_threshold: float
    run_dir: Path | None = None

def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(
        project_root=cfg_dir.parent.parent,
        documents=resolve(raw["documents"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log","run.log")),
        model=raw.get("model","qwen/qwen3.5-flash-02-23"),
        temperature=float(raw.get("temperature",0.0)),
        max_tokens=int(raw.get("max_tokens",32)),
        reasoning=str(raw.get("reasoning","none")),
        bi_threshold=float(raw.get("bi_threshold",0.35)),
        rerank_threshold=float(raw.get("rerank_threshold",0.6)),
    )

def bind_run_output_dir(c, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    c.run_dir=run_dir
    c.run_log=run_dir/Path(c.run_log).name
    return c

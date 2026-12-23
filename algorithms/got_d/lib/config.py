from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class Config:
    project_root: Path
    target: Path
    candidates: Path
    output_dir: Path
    run_log: Path
    select_k: int
    run_dir: Path | None = None


def load_config(path: Path) -> Config:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text())
    cfg_dir = path.parent

    def resolve(p):
        pp = Path(p)
        return pp if pp.is_absolute() else (cfg_dir / pp).resolve()

    return Config(
        project_root=cfg_dir.parent.parent,
        target=resolve(raw["target"]),
        candidates=resolve(raw["candidates"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        select_k=int(raw.get("select_k", 2)),
    )


def bind_run_output_dir(c: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    c.run_dir = run_dir
    c.run_log = run_dir / Path(c.run_log).name
    return c

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class SpellConfig:
    project_root: Path
    clusters: Path
    output_dir: Path
    questions_output: Path
    grounding_output: Path
    responses_output: Path
    verifications_output: Path
    kept_output: Path
    filtered_output: Path
    run_log: Path
    prompt_questioner: str
    prompt_questioner_history: str
    prompt_responder: str
    prompt_grounding: str
    prompt_verifier: str
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    n_question_docs: int
    group_size: int
    verifier_votes: int
    history_size: int
    max_clusters: int
    run_dir: Path | None = None

def load_config(path: Path) -> SpellConfig:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text())
    cfg_dir = path.parent
    def resolve(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (cfg_dir / pp).resolve()
    return SpellConfig(
        project_root=cfg_dir.parent.parent,
        clusters=resolve(raw["clusters"]),
        output_dir=resolve(raw["output_dir"]),
        questions_output=Path(raw["questions_output"]),
        grounding_output=Path(raw["grounding_output"]),
        responses_output=Path(raw["responses_output"]),
        verifications_output=Path(raw["verifications_output"]),
        kept_output=Path(raw["kept_output"]),
        filtered_output=Path(raw["filtered_output"]),
        run_log=Path(raw["run_log"]),
        prompt_questioner=str(raw["prompt_questioner"]),
        prompt_questioner_history=str(raw["prompt_questioner_history"]),
        prompt_responder=str(raw["prompt_responder"]),
        prompt_grounding=str(raw["prompt_grounding"]),
        prompt_verifier=str(raw["prompt_verifier"]),
        model=str(raw.get("model","qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature",0.7)),
        max_tokens=int(raw.get("max_tokens",1024)),
        reasoning=str(raw.get("reasoning","none")),
        n_question_docs=int(raw.get("n_question_docs",2)),
        group_size=int(raw.get("group_size",2)),
        verifier_votes=int(raw.get("verifier_votes",2)),
        history_size=int(raw.get("history_size",2)),
        max_clusters=int(raw.get("max_clusters",2)),
    )

def bind_run_output_dir(config: SpellConfig, run_dir: Path) -> SpellConfig:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    for attr in ("questions_output","grounding_output","responses_output","verifications_output","kept_output","filtered_output","run_log"):
        p = getattr(config, attr)
        setattr(config, attr, run_dir / Path(p).name)
    return config

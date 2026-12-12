"""Log an eval run to MLflow: params (what went in), metrics (what came out), artifacts.

Storage is local: mlflow.db (SQLite) + mlartifacts/ in the project root, both gitignored.
Browse with:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import os
from pathlib import Path

import mlflow

from querycraft.config import PROJECT_ROOT

EXPERIMENT = "querycraft-bird"


def default_tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"


def _artifact_location(tracking_uri: str) -> str:
    """mlartifacts/ next to the SQLite file in use (so tests never touch the real folder)."""
    if tracking_uri.startswith("sqlite:///"):
        db_file = Path(tracking_uri.removeprefix("sqlite:///"))
        return (db_file.parent / "mlartifacts").resolve().as_uri()
    return (PROJECT_ROOT / "mlartifacts").resolve().as_uri()


def params_from(config: dict) -> dict:
    keys = ["method", "model", "split", "use_evidence", "limit", "n_examples",
            "prompt_version", "prompt_fingerprint", "seed", "ollama_num_ctx",
            "max_attempts", "retry_on_empty", "retry_on_suspicious", "agent_version", "agent_fingerprint",
            "max_steps", "react_version", "react_fingerprint",
            "dspy_version", "dspy_program_version", "dspy_fingerprint", "program", "dspy_n_demos"]
    return {k: config.get(k) for k in keys}


def metrics_from(summary: dict) -> dict[str, float]:
    m = {
        "accuracy": summary["accuracy"],
        "accuracy_ci_low": summary["accuracy_ci95"][0],
        "accuracy_ci_high": summary["accuracy_ci95"][1],
        "n": summary["n"],
        "correct": summary["correct"],
        "prompt_tokens": summary["prompt_tokens"],
        "completion_tokens": summary["completion_tokens"],
        "latency_mean_s": summary["latency_mean_s"],
        "latency_p50_s": summary["latency_p50_s"],
        "latency_p90_s": summary["latency_p90_s"],
        "model_load_s": summary["model_load_s"],
        "wall_s": summary.get("wall_s", 0.0),
        "cost_usd": summary["cost_usd"],
        "cached_llm_calls": summary["cached_llm_calls"],
        "truncated_prompts": summary["truncated_prompts"],
        "cut_off_answers": summary["cut_off_answers"],
        "llm_calls_mean": summary.get("llm_calls_mean", 1.0),
        "first_attempt_accuracy": summary.get("first_attempt_accuracy", summary["accuracy"]),
        "retry_helped": summary.get("retry_helped", 0),
        "retry_hurt": summary.get("retry_hurt", 0),
    }
    if "submitted" in summary:  # ReAct: share of questions where the model chose to submit
        m["submitted_rate"] = summary["submitted"] / summary["n"] if summary["n"] else 0.0
        for tool, count in summary.get("tool_calls", {}).items():
            m[f"tool_calls_{tool}"] = count
    for diff, v in summary["by_difficulty"].items():
        m[f"accuracy_{diff}"] = v["accuracy"]
    for outcome, count in summary["outcomes"].items():
        m[f"outcome_{outcome}"] = count
    return {k: float(v) for k, v in m.items()}


def log_run(run_name: str, config: dict, summary: dict, out_dir: Path,
            tracking_uri: str | None = None) -> str:
    """Create one MLflow run for an eval; returns the MLflow run id."""
    uri = tracking_uri or default_tracking_uri()
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=_artifact_location(uri))
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params_from(config))
        mlflow.log_metrics(metrics_from(summary))
        mlflow.set_tags({
            "git_commit": config["git"]["commit"],
            "git_dirty": str(config["git"]["dirty"]),
            "started_at": config["started_at"],
        })
        for name in ("summary.json", "predictions.jsonl"):
            mlflow.log_artifact(str(out_dir / name))
        return run.info.run_id

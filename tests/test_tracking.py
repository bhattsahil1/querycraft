import json

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from querycraft.tracking import EXPERIMENT, log_run, metrics_from, params_from

CONFIG = {
    "method": "baseline", "model": "ollama/qwen2.5-coder:3b", "split": "dev",
    "use_evidence": True, "limit": None, "n_examples": 2, "prompt_version": "v1",
    "prompt_fingerprint": "d93b2600", "seed": 42, "ollama_num_ctx": 8192,
    "git": {"commit": "abc1234", "dirty": False}, "started_at": "2026-12-08T21:28:16",
}
SUMMARY = {
    "n": 2, "correct": 1, "accuracy": 0.5, "accuracy_ci95": [0.09, 0.91],
    "by_difficulty": {"simple": {"n": 1, "correct": 1, "accuracy": 1.0},
                      "moderate": {"n": 1, "correct": 0, "accuracy": 0.0}},
    "outcomes": {"match": 1, "pred_error": 1},
    "prompt_tokens": 6000, "completion_tokens": 40, "latency_mean_s": 1.5,
    "latency_p50_s": 1.5, "latency_p90_s": 2.0, "model_load_s": 3.0, "wall_s": 9.0,
    "cost_usd": 0.0, "cached_llm_calls": 0, "truncated_prompts": 0, "cut_off_answers": 0,
}


def test_metrics_flatten_difficulty_and_outcomes():
    m = metrics_from(SUMMARY)
    assert m["accuracy"] == 0.5 and m["accuracy_ci_low"] == 0.09
    assert m["accuracy_simple"] == 1.0 and m["accuracy_moderate"] == 0.0
    assert m["outcome_match"] == 1.0 and m["outcome_pred_error"] == 1.0
    assert all(isinstance(v, float) for v in m.values())


def test_params_include_prompt_identity():
    p = params_from(CONFIG)
    assert p["prompt_version"] == "v1" and p["prompt_fingerprint"] == "d93b2600"
    assert p["model"] == "ollama/qwen2.5-coder:3b"


@pytest.mark.filterwarnings("ignore")
def test_log_run_round_trip(tmp_path):
    out = tmp_path / "results" / "run1"
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps({"config": CONFIG, "summary": SUMMARY}))
    (out / "predictions.jsonl").write_text('{"question_id": 1}\n')

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    try:
        run_id = log_run("run1", CONFIG, SUMMARY, out, tracking_uri=uri)
        client = MlflowClient(tracking_uri=uri)
        run = client.get_run(run_id)
        assert run.data.params["prompt_fingerprint"] == "d93b2600"
        assert run.data.metrics["accuracy"] == 0.5
        assert run.data.tags["git_commit"] == "abc1234"
        assert client.get_experiment(run.info.experiment_id).name == EXPERIMENT
        artifacts = {a.path for a in client.list_artifacts(run_id)}
        assert artifacts == {"summary.json", "predictions.jsonl"}
        assert (tmp_path / "mlartifacts").is_dir()  # artifacts stay out of the real project
    finally:
        mlflow.set_tracking_uri(None)

"""Run one experiment: a method + a model over a split, scored by execution accuracy.

Usage:
    uv run python eval/run_eval.py                                   # baseline, dev model, dev split
    uv run python eval/run_eval.py --model qwen2.5-coder:7b
    uv run python eval/run_eval.py --limit 10 --no-evidence
    uv run python eval/run_eval.py --split test --allow-test         # final numbers only

Writes results/<run-name>/summary.json and predictions.jsonl, and logs the run to MLflow.
"""

from __future__ import annotations

import argparse
import os
import sys

from querycraft.benchmark import SPLIT_NAMES, load_split
from querycraft.config import PROJECT_ROOT, load_settings
from querycraft.llm import split_model
from querycraft.evaluate import (METHODS, RunConfig, run, run_config_record, run_name, save_run,
                                 summarize)


def main() -> None:
    settings = load_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=sorted(METHODS), default="baseline")
    p.add_argument("--model", default=settings.model_dev)
    p.add_argument("--split", choices=SPLIT_NAMES, default="dev")
    p.add_argument("--limit", type=int, help="only the first N questions (for quick checks)")
    p.add_argument("--no-evidence", action="store_true", help="leave BIRD's hints out of the prompt")
    p.add_argument("--no-cache", action="store_true", help="ignore cached LLM responses")
    p.add_argument("--allow-test", action="store_true", help="required to evaluate on the test split")
    p.add_argument("--no-mlflow", action="store_true", help="don't log this run to MLflow")
    p.add_argument("--max-attempts", type=int, default=3, help="agent: max SQL attempts per question")
    p.add_argument("--no-retry-empty", action="store_true",
                   help="agent: accept empty results instead of retrying")
    p.add_argument("--retry-suspicious", action="store_true",
                   help="agent: also retry when the result is a single 0 or contains NULLs")
    p.add_argument("--max-steps", type=int, default=6, help="react: max model calls per question")
    p.add_argument("--program", help="dspy: a saved program from eval/optimize.py (default: unoptimized)")
    args = p.parse_args()

    if args.split == "test" and not args.allow_test:
        sys.exit("The test split is held out for final numbers. Pass --allow-test if you mean it.")
    if args.no_cache:
        os.environ["QC_LLM_CACHE"] = "0"

    provider, model_name = split_model(args.model)  # "qwen..:3b" and "ollama/qwen..:3b" -> same name
    cfg = RunConfig(method=args.method, model=f"{provider}/{model_name}", split=args.split,
                    use_evidence=not args.no_evidence, limit=args.limit,
                    max_attempts=args.max_attempts, retry_on_empty=not args.no_retry_empty,
                    retry_on_suspicious=args.retry_suspicious,
                    max_steps=args.max_steps, program=args.program)
    if args.program and args.method != "dspy":
        sys.exit("--program only applies to --method dspy")
    examples = load_split(args.split)
    n = min(len(examples), args.limit or len(examples))
    config = run_config_record(cfg, n)
    if config["git"]["dirty"]:
        print("Note: uncommitted changes present; this run is recorded as dirty.\n")
    print(f"{cfg.method} | {cfg.model} | {cfg.split} ({n} questions) | "
          f"prompt {config['prompt_version']} ({config['prompt_fingerprint']}) | "
          f"evidence {'on' if cfg.use_evidence else 'off'}")
    if cfg.method == "agent":
        print(f"agent {config['agent_version']} ({config['agent_fingerprint']}) | "
              f"max attempts {cfg.max_attempts} | retry on empty {'on' if cfg.retry_on_empty else 'off'} | "
              f"retry on suspicious {'on' if cfg.retry_on_suspicious else 'off'}")
    if cfg.method == "react":
        print(f"react {config['react_version']} ({config['react_fingerprint']}) | "
              f"max steps {cfg.max_steps}")
    if cfg.method == "dspy":
        print(f"dspy {config['dspy_version']} | program {config['dspy_program_version']} "
              f"({config['dspy_fingerprint']}) | {cfg.program or 'unoptimized'} | "
              f"{config['dspy_n_demos']} demos")
    print()

    correct = 0

    def progress(i: int, total: int, rec: dict) -> None:
        nonlocal correct
        correct += rec["correct"]
        llm = rec["llm"] or {}
        tag = "cache" if llm.get("cached") else f"{llm.get('latency_s', 0):5.1f}s"
        calls = rec.get("n_llm_calls", 1)
        steps = f" {calls} calls" if calls != 1 else ""
        print(f"[{i:3}/{total}] q{rec['question_id']:<5} {rec['difficulty']:11} "
              f"{rec['outcome']:14} {tag:>6}{steps:9}   running acc {correct / i:6.1%}", flush=True)

    records, wall = run(examples, cfg, progress)
    summary = summarize(records)
    summary["wall_s"] = wall

    name = run_name(cfg)
    out_dir = PROJECT_ROOT / "results" / name
    save_run(out_dir, config, summary, records)
    print_summary(summary)
    print(f"\nSaved to {out_dir.relative_to(PROJECT_ROOT)}")
    if not args.no_mlflow:
        from querycraft.tracking import log_run  # imported late: MLflow is slow to import
        run_id = log_run(name, config, summary, out_dir)
        print(f"Logged to MLflow (run {run_id[:8]}). Browse with: "
              "uv run mlflow ui --backend-store-uri sqlite:///mlflow.db")


def print_summary(s: dict) -> None:
    lo, hi = s["accuracy_ci95"]
    print(f"\nExecution accuracy: {s['correct']}/{s['n']} = {s['accuracy']:.1%}  "
          f"(95% CI {lo:.1%} to {hi:.1%})")
    for d, v in s["by_difficulty"].items():
        print(f"  {d:12} {v['correct']:3}/{v['n']:<3} = {v['accuracy']:.1%}")
    print("Outcomes:  " + ", ".join(f"{k} {v}" for k, v in s["outcomes"].items()))
    print(f"Tokens:    {s['prompt_tokens']:,} prompt + {s['completion_tokens']:,} completion")
    print(f"Latency:   mean {s['latency_mean_s']:.2f}s, p50 {s['latency_p50_s']:.2f}s, "
          f"p90 {s['latency_p90_s']:.2f}s  (+{s['model_load_s']:.0f}s model loading)")
    print(f"Run time:  {s['wall_s']:.0f}s   cached LLM calls: {s['cached_llm_calls']}   "
          f"cost: ${s['cost_usd']:.2f}")
    if s["llm_calls_mean"] > 1:
        print(f"LLM calls: {s['llm_calls_total']} total, {s['llm_calls_mean']:.2f} per question")
        print(f"Retries:   first-attempt accuracy {s['first_attempt_accuracy']:.1%}; "
              f"retries rescued {s['retry_helped']}, broke {s['retry_hurt']}")
    if "submitted" in s:
        print(f"ReAct:     submitted {s['submitted']}/{s['n']} (rest hit the step limit); "
              "tool calls: " + ", ".join(f"{k} {v}" for k, v in s["tool_calls"].items()))
    if s["truncated_prompts"] or s["cut_off_answers"]:
        print(f"WARNING:   {s['truncated_prompts']} prompts near the context limit, "
              f"{s['cut_off_answers']} answers cut off by max_tokens")


if __name__ == "__main__":
    main()

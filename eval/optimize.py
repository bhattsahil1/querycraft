"""M4: optimize the DSPy SQL program on the train split, then save it.

Usage:
    uv run python eval/optimize.py --optimizer bootstrap --k 4 --seed 42 \
        [--model ollama/qwen2.5-coder:3b]

bootstrap (BootstrapFewShot): run the program on shuffled train questions and keep the
first k whose SQL returns the gold result (checked by execution, like the eval) as few-shot
demos. Demo schemas are dropped to fit the context window.

Writes results/programs/<name>.json (the program: contains benchmark text, so it stays out
of git) and <name>.meta.json (settings, demo question IDs, optimization cost). Evaluate with:
    uv run python eval/run_eval.py --method dspy --program results/programs/<name>.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime

import dspy

from querycraft.benchmark import load_split
from querycraft.config import PROJECT_ROOT
from querycraft.dspy_program import (
    SQLProgram, demo_questions, execution_metric, make_lm, program_fingerprint,
    strip_demo_schemas, to_dspy_example,
)
from querycraft.llm import split_model

PROGRAMS_DIR = PROJECT_ROOT / "results" / "programs"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--optimizer", choices=["bootstrap"], default="bootstrap")
    p.add_argument("--model", default="ollama/qwen2.5-coder:3b")
    p.add_argument("--k", type=int, default=4, help="number of few-shot demos")
    p.add_argument("--seed", type=int, default=42, help="shuffles the train questions")
    p.add_argument("--name", help="output name (default: <optimizer>_k<k>_seed<seed>_<model>)")
    p.add_argument("--force", action="store_true", help="overwrite an existing program")
    args = p.parse_args()

    provider, model_name = split_model(args.model)
    model = f"{provider}/{model_name}"
    name = args.name or f"{args.optimizer}_k{args.k}_seed{args.seed}_{model_name.replace(':', '-').replace('/', '_')}"
    out = PROGRAMS_DIR / f"{name}.json"
    if out.exists() and not args.force:
        sys.exit(f"{out} exists; pass --force to overwrite")

    train = sorted(load_split("train"), key=lambda e: e.question_id)
    random.Random(args.seed).shuffle(train)
    trainset = [to_dspy_example(ex) for ex in train]
    metric = execution_metric(train)

    lm, engine = make_lm(model)
    optimizer = dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=args.k,
                                      max_labeled_demos=0, max_rounds=1)
    print(f"{args.optimizer} | {model} | k={args.k} | seed={args.seed} | train pool {len(trainset)}")
    start = time.perf_counter()
    with dspy.context(lm=lm):
        program = optimizer.compile(SQLProgram(), trainset=trainset)
    seconds = time.perf_counter() - start

    n_demos = strip_demo_schemas(program)
    by_question = {ex.question: ex.question_id for ex in train}
    demo_ids = [by_question.get(q) for q in demo_questions(program)]
    tried = len(engine.calls)

    PROGRAMS_DIR.mkdir(parents=True, exist_ok=True)
    program.save(str(out))
    meta = {
        "name": name, "optimizer": args.optimizer, "model": model, "k": args.k, "seed": args.seed,
        "n_demos": n_demos, "demo_question_ids": demo_ids, "train_questions_tried": tried,
        "llm_calls": tried,
        "prompt_tokens": sum(c["prompt_tokens"] for c in engine.calls),
        "completion_tokens": sum(c["completion_tokens"] for c in engine.calls),
        "seconds": round(seconds, 1), "fingerprint": program_fingerprint(program),
        "dspy_version": dspy.__version__, "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (PROGRAMS_DIR / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\n{n_demos} demos from {tried} train questions tried ({n_demos / max(tried, 1):.0%} passed) "
          f"in {seconds:.0f}s, {meta['prompt_tokens']:,} prompt tokens")
    for qid, d in zip(demo_ids, (dict(d) for pr in program.predictors() for d in pr.demos)):
        print(f"\n  q{qid}: {d['question']}\n    hint: {d['hint'][:120]}\n    sql:  {' '.join(d['sql'].split())[:200]}")
    print(f"\nSaved {out}\nEvaluate: uv run python eval/run_eval.py --method dspy --model {model} "
          f"--program {out.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

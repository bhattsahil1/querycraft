# QueryCraft

A text-to-SQL data-analysis agent built with LangGraph, evaluated on the BIRD benchmark
by execution accuracy, with cost and latency tracked per question.

> Work in progress. Results table, architecture diagram and reproduction steps will land here.

## Setup

```bash
uv sync                 # create .venv and install dependencies
cp .env.example .env    # then fill in API keys
uv run pytest           # run tests
```

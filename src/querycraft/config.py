"""Settings loaded from environment variables (and a local .env file, if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    sql_timeout_s: float
    sql_max_rows: int
    llm_provider: str
    model_dev: str
    model_final: str
    llm_cache: bool


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    data_dir = Path(os.getenv("QC_DATA_DIR", "data"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    return Settings(
        data_dir=data_dir,
        sql_timeout_s=float(os.getenv("QC_SQL_TIMEOUT_S", "30")),
        sql_max_rows=int(os.getenv("QC_SQL_MAX_ROWS", "10000")),
        llm_provider=os.getenv("QC_LLM_PROVIDER", "anthropic"),
        model_dev=os.getenv("QC_MODEL_DEV", "claude-haiku-5-5"),
        model_final=os.getenv("QC_MODEL_FINAL", "claude-sonnet-5-5"),
        llm_cache=os.getenv("QC_LLM_CACHE", "1") != "0",
    )

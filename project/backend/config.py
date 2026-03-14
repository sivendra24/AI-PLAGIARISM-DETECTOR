"""Application configuration helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Environment-backed settings for the plagiarism platform."""

    base_dir: str
    upload_dir: str
    reports_dir: str
    mongodb_uri: str
    mongodb_db_name: str
    max_upload_mb: int
    keep_uploads: bool
    semantic_model_name: str
    ai_model_name: str
    serpapi_key: str
    internet_sentence_limit: int
    internet_result_limit: int
    internet_similarity_threshold: float
    sentence_similarity_threshold: float
    exact_similarity_threshold: float


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _as_float(value: str | None, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def load_settings() -> Settings:
    """Load settings from environment variables."""
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(backend_dir)
    upload_dir = os.path.join(base_dir, "uploads")
    reports_dir = os.path.join(base_dir, "reports")

    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    return Settings(
        base_dir=base_dir,
        upload_dir=upload_dir,
        reports_dir=reports_dir,
        mongodb_uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        mongodb_db_name=os.getenv("MONGODB_DB_NAME", "plagiarism_system"),
        max_upload_mb=max(1, _as_int(os.getenv("MAX_UPLOAD_MB"), 20)),
        keep_uploads=_as_bool(os.getenv("KEEP_UPLOADS"), False),
        semantic_model_name=os.getenv("SEMANTIC_MODEL_NAME", "all-MiniLM-L6-v2"),
        ai_model_name=os.getenv("AI_MODEL_NAME", "openai-community/roberta-base-openai-detector"),
        serpapi_key=os.getenv("SERPAPI_KEY", os.getenv("SERPAPI_API_KEY", "")),
        internet_sentence_limit=max(1, _as_int(os.getenv("INTERNET_SENTENCE_LIMIT"), 8)),
        internet_result_limit=max(1, _as_int(os.getenv("INTERNET_RESULT_LIMIT"), 3)),
        internet_similarity_threshold=_as_float(os.getenv("INTERNET_SIMILARITY_THRESHOLD"), 0.78),
        sentence_similarity_threshold=_as_float(os.getenv("SENTENCE_SIMILARITY_THRESHOLD"), 0.72),
        exact_similarity_threshold=_as_float(os.getenv("EXACT_SIMILARITY_THRESHOLD"), 0.9),
    )

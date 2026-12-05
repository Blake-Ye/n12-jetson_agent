"""Unified model backend factory for local llama-server, DeepSeek API, and offline tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai import OpenAIProvider

BackendKind = Literal["local", "deepseek", "test"]

DEFAULT_LOCAL_MODEL = "Qwen3-1.7B"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from `.env` without overriding existing environment variables."""
    if os.getenv("N12_DISABLE_DOTENV") == "1":
        return
    candidates = [env_path] if env_path is not None else [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value
        break


def build_model(
    backend: BackendKind,
    model_name: str | None = None,
    local_port: int = 8080,
    api_key: str | None = None,
    base_url: str | None = None,
) -> tuple[Any, str]:
    """Construct a PydanticAI model instance and return `(model, resolved_model_name)`."""
    if backend == "local":
        resolved_name = model_name or DEFAULT_LOCAL_MODEL
        resolved_base_url = base_url or f"http://127.0.0.1:{local_port}/v1"
        resolved_key = api_key or "local"
        provider = OpenAIProvider(base_url=resolved_base_url, api_key=resolved_key)
        return OpenAIChatModel(resolved_name, provider=provider), resolved_name

    if backend == "deepseek":
        _load_dotenv()
        raw_key = (
            api_key if (api_key is not None and api_key.strip()) else os.getenv("DEEPSEEK_API_KEY")
        )
        resolved_key = raw_key.strip() if raw_key else ""
        if not resolved_key:
            raise ValueError("DEEPSEEK_API_KEY is required for deepseek backend (set in env or .env)")
        resolved_name = model_name or os.getenv("DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_MODEL
        resolved_base_url = base_url or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_DEEPSEEK_BASE_URL
        provider = OpenAIProvider(base_url=resolved_base_url, api_key=resolved_key)
        return OpenAIChatModel(resolved_name, provider=provider), resolved_name

    if backend == "test":
        return TestModel(), "test-model"

    raise ValueError(f"Unsupported backend: {backend!r}. Expected one of: local, deepseek, test")

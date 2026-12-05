import pytest
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel

from n12_agent.backends import (
    DEFAULT_DEEPSEEK_BASE_URL,
    DEFAULT_DEEPSEEK_MODEL,
    DEFAULT_LOCAL_MODEL,
    build_model,
)


def test_local_backend_targets_loopback_llama_server():
    model, resolved_name = build_model("local", model_name="Qwen3-1.7B", local_port=8080)
    assert isinstance(model, OpenAIChatModel)
    assert resolved_name == "Qwen3-1.7B"
    assert model.base_url == "http://127.0.0.1:8080/v1/"


def test_local_backend_defaults_and_custom_port_or_base_url():
    model, resolved_name = build_model("local", local_port=9090)
    assert isinstance(model, OpenAIChatModel)
    assert resolved_name == DEFAULT_LOCAL_MODEL
    assert model.base_url == "http://127.0.0.1:9090/v1/"

    custom_model, _ = build_model("local", base_url="http://127.0.0.1:11434/v1")
    assert isinstance(custom_model, OpenAIChatModel)
    assert custom_model.base_url == "http://127.0.0.1:11434/v1/"


def test_deepseek_backend_requires_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        build_model("deepseek")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "   ")
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        build_model("deepseek")

    model, resolved_name = build_model(
        "deepseek", model_name="deepseek-v4.1-flash", api_key="sk-test"
    )
    assert isinstance(model, OpenAIChatModel)
    assert resolved_name == "deepseek-v4.1-flash"
    assert model.base_url == f"{DEFAULT_DEEPSEEK_BASE_URL}/"


def test_deepseek_backend_reads_env_defaults_and_base_url_override(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)

    model, resolved_name = build_model("deepseek")
    assert isinstance(model, OpenAIChatModel)
    assert resolved_name == DEFAULT_DEEPSEEK_MODEL
    assert model.base_url == f"{DEFAULT_DEEPSEEK_BASE_URL}/"

    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://proxy.example.com/v1")
    env_url_model, _ = build_model("deepseek")
    assert env_url_model.base_url == "https://proxy.example.com/v1/"

    arg_url_model, _ = build_model("deepseek", base_url="https://override.example.com/v1")
    assert arg_url_model.base_url == "https://override.example.com/v1/"


def test_offline_test_backend_returns_test_model():
    model, resolved_name = build_model("test")
    assert isinstance(model, TestModel)
    assert resolved_name == "test-model"


def test_unknown_backend_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported backend"):
        build_model("unknown")  # type: ignore[arg-type]

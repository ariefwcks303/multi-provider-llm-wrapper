import pytest
from app.config import load_settings


def test_load_settings():
    settings = load_settings()

    assert settings.provider in ["openrouter", "groq"]
    assert settings.api_key
    assert settings.model
    assert 0 <= settings.temperature <= 2

def set_valid_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")


def test_config_rejects_unsupported_provider(monkeypatch):
    set_valid_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "unsupported")

    with pytest.raises(ValueError, match="Unsupported provider"):
        load_settings()


def test_config_rejects_missing_api_key(monkeypatch):
    set_valid_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_API_KEY")

    with pytest.raises(ValueError, match="Missing API key"):
        load_settings()


def test_config_rejects_missing_model(monkeypatch):
    set_valid_env(monkeypatch)
    monkeypatch.delenv("OPENROUTER_MODEL")

    with pytest.raises(ValueError, match="Missing model"):
        load_settings()


def test_config_rejects_invalid_temperature(monkeypatch):
    set_valid_env(monkeypatch)
    monkeypatch.setenv("LLM_TEMPERATURE", "invalid")

    with pytest.raises(ValueError, match="valid number"):
        load_settings()


@pytest.mark.parametrize("temperature", ["-0.1", "2.1"])
def test_config_rejects_temperature_out_of_range(
    monkeypatch,
    temperature,
):
    set_valid_env(monkeypatch)
    monkeypatch.setenv("LLM_TEMPERATURE", temperature)

    with pytest.raises(ValueError, match="between 0 and 2"):
        load_settings()
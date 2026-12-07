
import pytest

from app.client import LLMClient


@pytest.mark.integration
def test_openrouter_real_api_call(monkeypatch):

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")

    client = LLMClient()

    try:
        response = client.generate(
            "Reply with exactly: Hello from OpenRouter"
        )

        assert response.content
        assert response.provider == "openrouter"
        assert response.model
        assert response.total_tokens is not None

        print("\nLLM Response:", response.content)
        print("Model:", response.model)
        print("Total Tokens:", response.total_tokens)

    finally:
        client.close()


@pytest.mark.integration
def test_groq_real_api_call(monkeypatch):

    monkeypatch.setenv("LLM_PROVIDER", "groq")

    client = LLMClient()

    try:
        response = client.generate(
            "Reply with exactly: Hello from Groq"
        )

        assert response.content
        assert response.provider == "groq"
        assert response.model
        assert response.total_tokens is not None

        print("\nLLM Response:", response.content)
        print("Model:", response.model)
        print("Total Tokens:", response.total_tokens)

    finally:
        client.close()
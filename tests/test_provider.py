import pytest
from unittest.mock import Mock
from openai import AuthenticationError
import httpx
from openai import (
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
)
from openai import RateLimitError
from app.providers.openrouter import OpenRouterProvider
from app.providers.groq import GroqProvider
from openai import NotFoundError
from openai import APITimeoutError
from openai import APIConnectionError
from app.providers.openai_compatible import OpenAICompatibleProvider



def test_openrouter_provider_initialization():
    provider = OpenRouterProvider(
        api_key="dummy-key",
        model="test-model",
    )

    assert provider.provider_name == "openrouter"
    assert provider.model == "test-model"
    assert str(provider.client.base_url).rstrip("/") == (
        "https://openrouter.ai/api/v1"
    )


def test_groq_provider_initialization():
    provider = GroqProvider(
        api_key="dummy-key",
        model="test-model",
    )

    assert provider.provider_name == "groq"
    assert provider.model == "test-model"
    assert str(provider.client.base_url).rstrip("/") == (
        "https://api.groq.com/openai/v1"
    )


def test_provider_handles_authentication_error():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions",
    )

    response = httpx.Response(
        401,
        request=request,
    )

    provider.client.chat.completions.create = Mock(
        side_effect=AuthenticationError(
            message="Unauthorized",
            response=response,
            body={"error": "Invalid API key"},
        )
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="authentication failed",
        ):
            provider.generate("Hello", 0.7)

    finally:
        provider.close()



def test_provider_handles_rate_limit_error():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions",
    )

    response = httpx.Response(
        429,
        request=request,
    )

    provider.client.chat.completions.create = Mock(
        side_effect=RateLimitError(
            message="Rate limit exceeded",
            response=response,
            body={"error": "Rate limit exceeded"},
        )
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="rate limit exceeded",
        ):
            provider.generate("Hello", 0.7)

    finally:
        provider.close()




def test_provider_handles_not_found_error():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions",
    )

    response = httpx.Response(
        404,
        request=request,
    )

    provider.client.chat.completions.create = Mock(
        side_effect=NotFoundError(
            message="Model not found",
            response=response,
            body={"error": "Model not found"},
        )
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="model or endpoint not found",
        ):
            provider.generate("Hello", 0.7)

    finally:
        provider.close()




def test_provider_handles_timeout_error():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions",
    )

    provider.client.chat.completions.create = Mock(
        side_effect=APITimeoutError(request=request)
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="request timed out",
        ):
            provider.generate("Hello", 0.7)

    finally:
        provider.close()



def test_provider_handles_connection_error():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions",
    )

    provider.client.chat.completions.create = Mock(
        side_effect=APIConnectionError(request=request)
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="connection failed",
        ):
            provider.generate("Hello", 0.7)

    finally:
        provider.close()


def test_provider_configures_timeout_and_retries(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        "app.providers.openai_compatible.OpenAI",
        FakeOpenAI,
    )

    OpenAICompatibleProvider(
        api_key="fake-key",
        base_url="https://example.com/v1",
        model="fake-model",
        provider_name="test",
    )

    assert captured["timeout"] == 30.0
    assert captured["max_retries"] == 2


def test_provider_rejects_empty_prompt():
    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    provider.client.chat.completions.create = Mock()

    try:
        with pytest.raises(ValueError, match="Prompt must be a non-empty string"):
            provider.generate("   ", 0.7)

        provider.client.chat.completions.create.assert_not_called()

    finally:
        provider.close()


def test_provider_handles_no_response_choices():
    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    mock_result = Mock()
    mock_result.choices = []

    provider.client.chat.completions.create = Mock(
        return_value=mock_result
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="no response choices",
        ):
            provider.generate("Hello", 0.7)
    finally:
        provider.close()


def test_provider_handles_none_content():
    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    mock_result = Mock()
    mock_result.choices = [
        Mock(message=Mock(content=None))
    ]

    provider.client.chat.completions.create = Mock(
        return_value=mock_result
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="empty content",
        ):
            provider.generate("Hello", 0.7)
    finally:
        provider.close()

import pytest
from unittest.mock import Mock

import httpx
from openai import (
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
    APIConnectionError,
)

from app.exceptions import (
    LLMAuthenticationError,
    LLMConnectionError,
    LLMModelNotFoundError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
)

from app.providers.openrouter import OpenRouterProvider
from app.providers.groq import GroqProvider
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

    response = httpx.Response(401, request=request)

    provider.client.chat.completions.create = Mock(
        side_effect=AuthenticationError(
            message="Unauthorized",
            response=response,
            body={"error": "Invalid API key"},
        )
    )

    try:
        with pytest.raises(
            LLMAuthenticationError,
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

    response = httpx.Response(429, request=request)

    provider.client.chat.completions.create = Mock(
        side_effect=RateLimitError(
            message="Rate limit exceeded",
            response=response,
            body={"error": "Rate limit exceeded"},
        )
    )

    try:
        with pytest.raises(
            LLMRateLimitError,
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

    response = httpx.Response(404, request=request)

    provider.client.chat.completions.create = Mock(
        side_effect=NotFoundError(
            message="Model not found",
            response=response,
            body={"error": "Model not found"},
        )
    )

    try:
        with pytest.raises(
            LLMModelNotFoundError,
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
            LLMTimeoutError,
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
            LLMConnectionError,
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
        with pytest.raises(
            ValueError,
            match="Prompt must be a non-empty string",
        ):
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
            LLMProviderError,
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
            LLMProviderError,
            match="empty content",
        ):
            provider.generate("Hello", 0.7)
    finally:
        provider.close()



def test_provider_preserves_original_exception_cause():
    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    request = httpx.Request(
        "POST",
        "https://openrouter.ai/api/v1/chat/completions",
    )

    response = httpx.Response(429, request=request)

    original_error = RateLimitError(
        message="Rate limit exceeded",
        response=response,
        body={"error": "Rate limit exceeded"},
    )

    provider.client.chat.completions.create = Mock(
        side_effect=original_error
    )

    try:
        with pytest.raises(LLMRateLimitError) as exc_info:
            provider.generate("Hello", 0.7)

        assert exc_info.value.__cause__ is original_error

    finally:
        provider.close()




def test_provider_rejects_invalid_prompt():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    provider.client.chat.completions.create = Mock()

    try:
        with pytest.raises(ValueError):
            provider.generate(123, 0.7)

        provider.client.chat.completions.create.assert_not_called()

    finally:
        provider.close()


def test_provider_rejects_invalid_temperature():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    provider.client.chat.completions.create = Mock()

    try:
        with pytest.raises(
            ValueError,
            match="Temperature must be a number between 0 and 2",
        ):
            provider.generate("Hello", 3.0)

        provider.client.chat.completions.create.assert_not_called()

    finally:
        provider.close()



def test_provider_forwards_generation_parameters():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    mock_result = Mock()
    mock_result.choices = [
        Mock(message=Mock(content="Hello from mock"))
    ]
    mock_result.usage = None

    mock_create = Mock(return_value=mock_result)
    provider.client.chat.completions.create = mock_create

    try:
        response = provider.chat(
            messages=[
                {"role": "user", "content": "Hello"}
            ],
            temperature=0.5,
            top_p=0.9,
            top_k=40,
            max_tokens=500,
        )

        mock_create.assert_called_once_with(
            model="fake-model",
            messages=[
                {"role": "user", "content": "Hello"}
            ],
            temperature=0.5,
            top_p=0.9,
            max_tokens=500,
            extra_body={"top_k": 40},
        )

        assert response.content == "Hello from mock"

    finally:
        provider.close()


def test_provider_omits_optional_generation_parameters():

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    mock_result = Mock()
    mock_result.choices = [
        Mock(message=Mock(content="Default parameters"))
    ]
    mock_result.usage = None

    mock_create = Mock(return_value=mock_result)
    provider.client.chat.completions.create = mock_create

    try:
        provider.chat(
            messages=[
                {"role": "user", "content": "Hello"}
            ],
            temperature=0.7,
        )

        mock_create.assert_called_once_with(
            model="fake-model",
            messages=[
                {"role": "user", "content": "Hello"}
            ],
            temperature=0.7,
        )

    finally:
        provider.close()


@pytest.mark.parametrize(
    "parameter",
    [
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_k": 0},
        {"top_k": 1.5},
        {"max_tokens": 0},
        {"max_tokens": 1.5},
    ],
)
def test_provider_rejects_invalid_generation_parameters(parameter):

    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    mock_create = Mock()
    provider.client.chat.completions.create = mock_create

    try:
        with pytest.raises(ValueError):
            provider.chat(
                messages=[
                    {"role": "user", "content": "Hello"}
                ],
                temperature=0.7,
                **parameter,
            )

        mock_create.assert_not_called()

    finally:
        provider.close()


def test_provider_structured_forwards_generation_parameters():
    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    mock_message = Mock()
    mock_message.content = '{"answer": "Hello"}'
    mock_message.refusal = None

    mock_choice = Mock()
    mock_choice.message = mock_message
    mock_choice.finish_reason = "stop"

    mock_result = Mock()
    mock_result.choices = [mock_choice]
    mock_result.usage = None

    mock_create = Mock(return_value=mock_result)
    provider.client.chat.completions.create = mock_create

    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
        },
        "required": ["answer"],
        "additionalProperties": False,
    }

    try:
        response = provider.structured(
            messages=[
                {"role": "user", "content": "Say hello"}
            ],
            json_schema=schema,
            schema_name="hello_response",
            temperature=0.3,
            top_p=0.9,
            top_k=40,
            max_tokens=500,
        )

        kwargs = mock_create.call_args.kwargs

        assert kwargs["temperature"] == 0.3
        assert kwargs["top_p"] == 0.9
        assert kwargs["max_tokens"] == 500
        assert kwargs["extra_body"] == {"top_k": 40}

        # Pastikan JSON Schema response format tetap dipertahankan.
        assert kwargs["response_format"]["type"] == "json_schema"
        assert (
            kwargs["response_format"]["json_schema"]["name"]
            == "hello_response"
        )

        assert response.content == '{"answer": "Hello"}'

    finally:
        provider.close()


def test_provider_stream_forwards_generation_parameters():
    provider = OpenRouterProvider(
        api_key="fake-key",
        model="fake-model",
    )

    chunks = [
        Mock(choices=[Mock(delta=Mock(content="Hello"))]),
        Mock(choices=[Mock(delta=Mock(content=" world"))]),
    ]

    mock_stream = Mock()
    mock_stream.__iter__ = Mock(return_value=iter(chunks))
    mock_stream.close = Mock()

    mock_create = Mock(return_value=mock_stream)
    provider.client.chat.completions.create = mock_create

    try:
        result = list(
            provider.stream(
                messages=[
                    {"role": "user", "content": "Say hello"}
                ],
                temperature=0.3,
                top_p=0.9,
                top_k=40,
                max_tokens=500,
            )
        )

        kwargs = mock_create.call_args.kwargs

        assert kwargs["temperature"] == 0.3
        assert kwargs["top_p"] == 0.9
        assert kwargs["max_tokens"] == 500
        assert kwargs["extra_body"] == {"top_k": 40}
        assert kwargs["stream"] is True

        assert result == ["Hello", " world"]
        mock_stream.close.assert_called_once()

    finally:
        provider.close()


def test_extract_token_usage_with_complete_usage():
    provider = OpenAICompatibleProvider(
        api_key="dummy-key",
        base_url="https://example.com/v1",
        model="test-model",
        provider_name="test-provider",
    )

    usage = Mock(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
    )

    try:
        result = provider._extract_token_usage(usage)

        assert result == {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        }
    finally:
        provider.close()


def test_extract_token_usage_calculates_missing_total():
    provider = OpenAICompatibleProvider(
        api_key="dummy-key",
        base_url="https://example.com/v1",
        model="test-model",
        provider_name="test-provider",
    )

    usage = Mock(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=None,
    )

    try:
        result = provider._extract_token_usage(usage)

        assert result["total_tokens"] == 150
    finally:
        provider.close()


def test_extract_token_usage_with_none_usage():
    provider = OpenAICompatibleProvider(
        api_key="dummy-key",
        base_url="https://example.com/v1",
        model="test-model",
        provider_name="test-provider",
    )

    try:
        result = provider._extract_token_usage(None)

        assert result == {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }
    finally:
        provider.close()


def test_extract_token_usage_with_partial_usage():
    provider = OpenAICompatibleProvider(
        api_key="dummy-key",
        base_url="https://example.com/v1",
        model="test-model",
        provider_name="test-provider",
    )

    usage = Mock(
        prompt_tokens=100,
        completion_tokens=None,
        total_tokens=None,
    )

    try:
        result = provider._extract_token_usage(usage)

        assert result == {
            "prompt_tokens": 100,
            "completion_tokens": None,
            "total_tokens": None,
        }
    finally:
        provider.close()
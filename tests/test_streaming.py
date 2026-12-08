import httpx
import pytest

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
    LLMRateLimitError,
    LLMTimeoutError,
)


from unittest.mock import Mock

from app.providers.openai_compatible import OpenAICompatibleProvider


def create_provider():
    return OpenAICompatibleProvider(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="test-model",
        provider_name="test-provider",
    )


def create_chunk(content):
    chunk = Mock()
    chunk.choices = [
        Mock(delta=Mock(content=content))
    ]
    return chunk


def create_api_error(error_type):
    request = httpx.Request(
        "POST",
        "https://example.com/v1/chat/completions",
    )

    if error_type == APITimeoutError:
        return APITimeoutError(request=request)

    if error_type == APIConnectionError:
        return APIConnectionError(request=request)

    status_codes = {
        AuthenticationError: 401,
        NotFoundError: 404,
        RateLimitError: 429,
    }

    status_code = status_codes[error_type]

    response = httpx.Response(
        status_code,
        request=request,
    )

    return error_type(
        message="Test API error",
        response=response,
        body={"error": "Test API error"},
    )


def test_stream_returns_text_chunks():
    provider = create_provider()

    chunks = [
        create_chunk("Hello"),
        create_chunk(" "),
        create_chunk("World"),
    ]

    mock_stream = Mock()
    mock_stream.__iter__ = Mock(return_value=iter(chunks))
    provider.client.chat.completions.create = Mock(
        return_value=mock_stream
    )

    result = list(
        provider.stream(
            messages=[
                {"role": "user", "content": "Say hello"}
            ],
            temperature=0.7,
        )
    )

    assert result == ["Hello", " ", "World"]

    provider.client.close()


def test_stream_skips_empty_content():
    provider = create_provider()

    chunks = [
        create_chunk("Hello"),
        create_chunk(None),
        create_chunk("World"),
    ]

    mock_stream = Mock()
    mock_stream.__iter__ = Mock(return_value=iter(chunks))
    provider.client.chat.completions.create = Mock(
        return_value=mock_stream
    )

    result = list(
        provider.stream(
            messages=[
                {"role": "user", "content": "Say hello"}
            ],
            temperature=0.7,
        )
    )

    assert result == ["Hello", "World"]

    provider.client.close()


def test_stream_closes_response_stream():
    provider = create_provider()

    mock_stream = Mock()
    mock_stream.__iter__ = Mock(return_value=iter([]))
    provider.client.chat.completions.create = Mock(
        return_value=mock_stream
    )

    result = list(
        provider.stream(
            messages=[
                {"role": "user", "content": "Say hello"}
            ],
            temperature=0.7,
        )
    )

    assert result == []
    mock_stream.close.assert_called_once()

    provider.client.close()


def test_stream_handles_timeout_error():
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        side_effect=create_api_error(APITimeoutError)
    )

    with pytest.raises(LLMTimeoutError):
        list(
            provider.stream(
                messages=[{"role": "user", "content": "Hello"}],
                temperature=0.7,
            )
        )

    provider.client.close()


def test_stream_handles_authentication_error():
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        side_effect=create_api_error(AuthenticationError)
    )

    with pytest.raises(LLMAuthenticationError):
        list(
            provider.stream(
                messages=[{"role": "user", "content": "Hello"}],
                temperature=0.7,
            )
        )

    provider.client.close()


def test_stream_handles_not_found_error():
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        side_effect=create_api_error(NotFoundError)
    )

    with pytest.raises(LLMModelNotFoundError):
        list(
            provider.stream(
                messages=[{"role": "user", "content": "Hello"}],
                temperature=0.7,
            )
        )

    provider.client.close()


def test_stream_handles_rate_limit_error():
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        side_effect=create_api_error(RateLimitError)
    )

    with pytest.raises(LLMRateLimitError):
        list(
            provider.stream(
                messages=[{"role": "user", "content": "Hello"}],
                temperature=0.7,
            )
        )

    provider.client.close()


def test_stream_handles_connection_error():
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        side_effect=create_api_error(APIConnectionError)
    )

    with pytest.raises(LLMConnectionError):
        list(
            provider.stream(
                messages=[{"role": "user", "content": "Hello"}],
                temperature=0.7,
            )
        )

    provider.client.close()


import json
from unittest.mock import Mock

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
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMInvalidStructuredOutputError,
    LLMRefusalError,
    LLMIncompleteResponseError,
    LLMInvalidStructuredOutputError,
    LLMContentFilterError,
    LLMInvalidStructuredOutputError,
)

from app.providers.openai_compatible import OpenAICompatibleProvider


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def create_provider():
    return OpenAICompatibleProvider(
        api_key="test-api-key",
        base_url="https://example.com/v1",
        model="test-model",
        provider_name="test-provider",
    )


def create_response(content):
    return Mock(
        choices=[
            Mock(message=Mock(
                    content=content,
                    refusal=None,
                ),
                finish_reason="stop",
            )
        ],
        usage=Mock(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
    )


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

    response = httpx.Response(
        status_codes[error_type],
        request=request,
    )

    return error_type(
        message="Test API error",
        response=response,
        body={"error": "Test API error"},
    )


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def valid_schema():
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name", "age"],
        "additionalProperties": False,
    }


@pytest.fixture
def valid_messages():
    return [
        {
            "role": "user",
            "content": "John is 25 years old.",
        }
    ]


# --------------------------------------------------
# Core Structured Output Tests
# --------------------------------------------------

def test_structured_returns_llm_response(
    valid_schema,
    valid_messages,
):
    provider = create_provider()

    expected_content = json.dumps({
        "name": "John",
        "age": 25,
    })

    provider.client.chat.completions.create = Mock(
        return_value=create_response(expected_content)
    )

    try:
        response = provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="candidate_profile",
            temperature=0.7,
        )

        assert response.content == expected_content
        assert response.provider == "test-provider"
        assert response.model == "test-model"
        assert response.prompt_tokens == 10
        assert response.completion_tokens == 20
        assert response.total_tokens == 30

    finally:
        provider.close()


def test_structured_sends_correct_response_format(
    valid_schema,
    valid_messages,
):
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        return_value=create_response(
            '{"name": "John", "age": 25}'
        )
    )

    try:
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="candidate_profile",
            temperature=0.7,
        )

        call_kwargs = (
            provider.client.chat.completions.create.call_args.kwargs
        )

        assert call_kwargs["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "candidate_profile",
                "strict": True,
                "schema": valid_schema,
            },
        }

    finally:
        provider.close()


def test_structured_handles_no_response_choices(
    valid_schema,
    valid_messages,
):
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        return_value=Mock(choices=[], usage=None)
    )

    try:
        with pytest.raises(LLMProviderError):
            provider.structured(
                messages=valid_messages,
                json_schema=valid_schema,
                schema_name="candidate_profile",
                temperature=0.7,
            )

    finally:
        provider.close()


def test_structured_handles_none_content(
    valid_schema,
    valid_messages,
):
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        return_value=create_response(None)
    )

    try:
        with pytest.raises(LLMInvalidStructuredOutputError):
            provider.structured(
                messages=valid_messages,
                json_schema=valid_schema,
                schema_name="candidate_profile",
                temperature=0.7,
            )

    finally:
        provider.close()


# --------------------------------------------------
# Error Handling Tests
# --------------------------------------------------

@pytest.mark.parametrize(
    ("error_type", "expected_exception"),
    [
        (APITimeoutError, LLMTimeoutError),
        (AuthenticationError, LLMAuthenticationError),
        (NotFoundError, LLMModelNotFoundError),
        (RateLimitError, LLMRateLimitError),
        (APIConnectionError, LLMConnectionError),
    ],
)
def test_structured_maps_api_errors(
    valid_schema,
    valid_messages,
    error_type,
    expected_exception,
):
    provider = create_provider()

    provider.client.chat.completions.create = Mock(
        side_effect=create_api_error(error_type)
    )

    try:
        with pytest.raises(expected_exception):
            provider.structured(
                messages=valid_messages,
                json_schema=valid_schema,
                schema_name="candidate_profile",
                temperature=0.7,
            )

    finally:
        provider.close()


# --------------------------------------------------
# Input Validation Tests
# --------------------------------------------------

def test_structured_rejects_invalid_messages(valid_schema):
    provider = create_provider()

    mock_create = Mock()
    provider.client.chat.completions.create = mock_create

    try:
        with pytest.raises(ValueError):
            provider.structured(
                messages=[],
                json_schema=valid_schema,
                schema_name="candidate_profile",
                temperature=0.7,
            )

        mock_create.assert_not_called()

    finally:
        provider.close()


def test_structured_rejects_invalid_temperature(
    valid_schema,
    valid_messages,
):
    provider = create_provider()

    mock_create = Mock()
    provider.client.chat.completions.create = mock_create

    try:
        with pytest.raises(ValueError):
            provider.structured(
                messages=valid_messages,
                json_schema=valid_schema,
                schema_name="candidate_profile",
                temperature=3.0,
            )

        mock_create.assert_not_called()

    finally:
        provider.close()


def test_structured_rejects_invalid_json_schema(valid_messages):
    provider = create_provider()

    mock_create = Mock()
    provider.client.chat.completions.create = mock_create

    invalid_schema = {
        "type": "invalid_type",
    }

    try:
        with pytest.raises(ValueError):
            provider.structured(
                messages=valid_messages,
                json_schema=invalid_schema,
                schema_name="candidate_profile",
                temperature=0.7,
            )

        mock_create.assert_not_called()

    finally:
        provider.close()


def test_structured_rejects_invalid_schema_name(
    valid_schema,
    valid_messages,
):
    provider = create_provider()

    mock_create = Mock()
    provider.client.chat.completions.create = mock_create

    try:
        with pytest.raises(ValueError):
            provider.structured(
                messages=valid_messages,
                json_schema=valid_schema,
                schema_name="",
                temperature=0.7,
            )

        mock_create.assert_not_called()

    finally:
        provider.close()



def test_structured_handles_refusal(valid_messages, valid_schema):
    provider = create_provider()

    response = create_response('{"name": "Arief", "age": 25}')
    response.choices[0].message.refusal = "I cannot fulfill this request"

    provider.client.chat.completions.create = Mock(
        return_value=response
    )

    with pytest.raises(LLMRefusalError):
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="test_schema",
            temperature=0.7,
        )


def test_structured_handles_incomplete_response(valid_messages, valid_schema):
    provider = create_provider()

    response = create_response('{"name": "Arief"')
    response.choices[0].finish_reason = "length"

    provider.client.chat.completions.create = Mock(
        return_value=response
    )

    with pytest.raises(LLMIncompleteResponseError):
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="test_schema",
            temperature=0.7,
        )


def test_structured_handles_invalid_json(valid_messages, valid_schema):
    provider = create_provider()

    response = create_response(
        '{"name": "Arief", "age": 25'
    )

    provider.client.chat.completions.create = Mock(
        return_value=response
    )

    with pytest.raises(LLMInvalidStructuredOutputError):
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="test_schema",
            temperature=0.7,
        )


def test_structured_handles_schema_mismatch(valid_messages, valid_schema):
    provider = create_provider()

    # Valid JSON, but age must be an integer.
    response = create_response(
        '{"name": "Arief", "age": "twenty-five"}'
    )

    provider.client.chat.completions.create = Mock(
        return_value=response
    )

    with pytest.raises(LLMInvalidStructuredOutputError):
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="test_schema",
            temperature=0.7,
        )



def test_structured_handles_content_filter(valid_messages, valid_schema):
    provider = create_provider()

    response = create_response('{"name": "Arief", "age": 25}')
    response.choices[0].finish_reason = "content_filter"

    provider.client.chat.completions.create = Mock(
        return_value=response
    )

    with pytest.raises(LLMContentFilterError):
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="test_schema",
            temperature=0.7,
        )


@pytest.mark.parametrize(
    "finish_reason",
    ["tool_calls", "function_call"],
)
def test_structured_handles_unsupported_finish_reason(
    valid_messages,
    valid_schema,
    finish_reason,
):
    provider = create_provider()

    response = create_response('{"name": "Arief", "age": 25}')
    response.choices[0].finish_reason = finish_reason

    provider.client.chat.completions.create = Mock(
        return_value=response
    )

    with pytest.raises(LLMInvalidStructuredOutputError):
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="test_schema",
            temperature=0.7,
        )


@pytest.mark.parametrize(
    "finish_reason",
    ["tool_calls", "function_call"],
)
def test_structured_handles_unsupported_finish_reason(
    valid_messages,
    valid_schema,
    finish_reason,
):
    provider = create_provider()

    response = create_response('{"name": "Arief", "age": 25}')
    response.choices[0].finish_reason = finish_reason

    provider.client.chat.completions.create = Mock(
        return_value=response
    )

    with pytest.raises(LLMInvalidStructuredOutputError):
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="test_schema",
            temperature=0.7,
        )



@pytest.mark.parametrize(
    "finish_reason",
    ["tool_calls", "function_call"],
)
def test_structured_handles_unsupported_finish_reason(
    valid_messages,
    valid_schema,
    finish_reason,
):
    provider = create_provider()

    response = create_response('{"name": "Arief", "age": 25}')
    response.choices[0].finish_reason = finish_reason

    provider.client.chat.completions.create = Mock(
        return_value=response
    )

    with pytest.raises(LLMInvalidStructuredOutputError):
        provider.structured(
            messages=valid_messages,
            json_schema=valid_schema,
            schema_name="test_schema",
            temperature=0.7,
        )

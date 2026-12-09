from unittest.mock import MagicMock

import pytest

from app.client import LLMClient
from app.config import Settings
from app.observability.metrics import MetricsCollector
from app.observability.models import RequestMetrics
from app.schemas import LLMResponse

def test_request_metrics_creation():
    metrics = RequestMetrics(
        request_id="req-123",
        provider="openrouter",
        model="test-model",
        operation="chat",
        status="success",
        latency_ms=1250.5,
    )

    assert metrics.request_id == "req-123"
    assert metrics.provider == "openrouter"
    assert metrics.model == "test-model"
    assert metrics.operation == "chat"
    assert metrics.status == "success"
    assert metrics.latency_ms == 1250.5
    assert metrics.error_type is None


def test_request_metrics_with_error():
    metrics = RequestMetrics(
        request_id="req-456",
        provider="groq",
        model="test-model",
        operation="generate",
        status="error",
        latency_ms=500.0,
        error_type="LLMTimeoutError",
    )

    assert metrics.status == "error"
    assert metrics.error_type == "LLMTimeoutError"

def test_metrics_collector_records_request():
    collector = MetricsCollector()

    start_time = collector.start_timer()

    metrics = collector.record(
        start_time=start_time,
        provider="openrouter",
        model="test-model",
        operation="chat",
        status="success",
    )

    assert metrics.provider == "openrouter"
    assert metrics.model == "test-model"
    assert metrics.operation == "chat"
    assert metrics.status == "success"
    assert metrics.request_id
    assert metrics.latency_ms >= 0
    assert metrics.error_type is None


def test_metrics_collector_records_error():
    collector = MetricsCollector()

    start_time = collector.start_timer()

    metrics = collector.record(
        start_time=start_time,
        provider="groq",
        model="test-model",
        operation="generate",
        status="error",
        error_type="LLMTimeoutError",
    )

    assert metrics.status == "error"
    assert metrics.error_type == "LLMTimeoutError"


def test_metrics_collector_get_records_returns_copy():
    collector = MetricsCollector()

    start_time = collector.start_timer()

    collector.record(
        start_time=start_time,
        provider="groq",
        model="test-model",
        operation="chat",
        status="success",
    )

    records = collector.get_records()
    records.clear()

    assert len(collector.get_records()) == 1

def test_llm_client_records_success_metrics():

    settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    expected_response = LLMResponse(
        content="Hello",
        provider="openrouter",
        model="test-model",
    )

    mock_provider = MagicMock()
    mock_provider.provider_name = "openrouter"
    mock_provider.model = "test-model"
    mock_provider.generate.return_value = expected_response

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    response = client.generate("Hello")

    records = client.metrics_collector.get_records()

    assert response is expected_response
    assert len(records) == 1

    metrics = records[0]

    assert metrics.provider == "openrouter"
    assert metrics.model == "test-model"
    assert metrics.operation == "generate"
    assert metrics.status == "success"
    assert metrics.latency_ms >= 0
    assert metrics.request_id
    assert metrics.error_type is None

def test_llm_client_records_error_metrics():

    settings = Settings(
        provider="groq",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()
    mock_provider.provider_name = "groq"
    mock_provider.model = "test-model"

    expected_error = RuntimeError("Provider failed")
    mock_provider.generate.side_effect = expected_error

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    with pytest.raises(RuntimeError) as error:
        client.generate("Hello")

    records = client.metrics_collector.get_records()

    assert error.value is expected_error
    assert len(records) == 1

    metrics = records[0]

    assert metrics.provider == "groq"
    assert metrics.model == "test-model"
    assert metrics.operation == "generate"
    assert metrics.status == "error"
    assert metrics.error_type == "RuntimeError"
    assert metrics.latency_ms >= 0

def test_llm_client_records_chat_metrics():

    settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()
    mock_provider.provider_name = "openrouter"
    mock_provider.model = "test-model"
    mock_provider.chat.return_value = LLMResponse(
        content="Chat response",
        provider="openrouter",
        model="test-model",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
    )

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    messages = [{"role": "user", "content": "Hello"}]

    client.chat(messages)

    metrics = client.metrics_collector.get_records()[0]

    assert metrics.operation == "chat"
    assert metrics.status == "success"
    assert metrics.prompt_tokens == 100
    assert metrics.completion_tokens == 50
    assert metrics.total_tokens == 150

def test_llm_client_records_structured_metrics():

    settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()
    mock_provider.provider_name = "openrouter"
    mock_provider.model = "test-model"
    mock_provider.structured.return_value = LLMResponse(
        content='{"answer": "Hello"}',
        provider="openrouter",
        model="test-model",
    )

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    messages = [{"role": "user", "content": "Hello"}]
    json_schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
        },
        "required": ["answer"],
        "additionalProperties": False,
    }

    client.structured(
        messages=messages,
        json_schema=json_schema,
        schema_name="test_response",
    )

    metrics = client.metrics_collector.get_records()[0]

    assert metrics.operation == "structured"
    assert metrics.status == "success"


def test_llm_client_records_stream_success_metrics():

    settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()
    mock_provider.provider_name = "openrouter"
    mock_provider.model = "test-model"
    mock_provider.stream.return_value = iter(["Hello", " ", "World"])

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    messages = [{"role": "user", "content": "Hello"}]

    result = list(client.stream(messages))

    metrics = client.metrics_collector.get_records()[0]

    assert result == ["Hello", " ", "World"]
    assert metrics.operation == "stream"
    assert metrics.status == "success"
    assert metrics.ttft_ms is not None
    assert metrics.ttft_ms >= 0

def test_llm_client_records_stream_error_metrics():

    settings = Settings(
        provider="groq",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    def failing_stream():
        yield "Hello"
        raise RuntimeError("Stream failed")

    mock_provider = MagicMock()
    mock_provider.provider_name = "groq"
    mock_provider.model = "test-model"
    mock_provider.stream.return_value = failing_stream()

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    messages = [{"role": "user", "content": "Hello"}]

    with pytest.raises(RuntimeError, match="Stream failed"):
        list(client.stream(messages))

    metrics = client.metrics_collector.get_records()[0]

    assert metrics.operation == "stream"
    assert metrics.status == "error"
    assert metrics.error_type == "RuntimeError"
    assert metrics.ttft_ms is not None

def test_llm_client_records_empty_stream():

    settings = Settings(
        provider="groq",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()
    mock_provider.provider_name = "groq"
    mock_provider.model = "test-model"
    mock_provider.stream.return_value = iter([])

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    messages = [{"role": "user", "content": "Hello"}]

    result = list(client.stream(messages))

    metrics = client.metrics_collector.get_records()[0]

    assert result == []
    assert metrics.status == "success"
    assert metrics.ttft_ms is None

def test_llm_client_records_stream_interruption():

    settings = Settings(
        provider="groq",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()
    mock_provider.provider_name = "groq"
    mock_provider.model = "test-model"
    mock_provider.stream.return_value = iter(
        ["Hello", " ", "World"]
    )

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    messages = [{"role": "user", "content": "Hello"}]

    stream = client.stream(messages)

    assert next(stream) == "Hello"

    stream.close()

    metrics = client.metrics_collector.get_records()[0]

    assert metrics.operation == "stream"
    assert metrics.status == "error"
    assert metrics.error_type == "StreamInterruptedError"
    assert metrics.ttft_ms is not None

def test_metrics_collector_records_token_usage():
    collector = MetricsCollector()

    start_time = collector.start_timer()

    metrics = collector.record(
        start_time=start_time,
        provider="openrouter",
        model="test-model",
        operation="chat",
        status="success",
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
    )

    assert metrics.prompt_tokens == 100
    assert metrics.completion_tokens == 50
    assert metrics.total_tokens == 150

def test_llm_client_closes_underlying_stream_on_interruption():

    settings = Settings(
        provider="groq",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()
    mock_provider.provider_name = "groq"
    mock_provider.model = "test-model"

    mock_iterator = MagicMock()
    mock_iterator.__iter__.return_value = iter(["Hello", "World"])

    mock_provider.stream.return_value = mock_iterator

    client = LLMClient(
        provider=mock_provider,
        settings=settings,
    )

    messages = [{"role": "user", "content": "Hello"}]

    stream = client.stream(messages)

    assert next(stream) == "Hello"

    stream.close()

    mock_iterator.close.assert_called_once()
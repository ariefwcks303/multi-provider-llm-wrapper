
from unittest.mock import MagicMock, patch

from app.client import LLMClient
from app.schemas import LLMResponse
from app.config import Settings
import pytest



@patch("app.client.create_provider")
@patch("app.client.load_settings")
def test_llm_client_generate(mock_load_settings, mock_create_provider):

    mock_load_settings.return_value = MagicMock(
        temperature=0.7
    )

    expected_response = LLMResponse(
        content="Hello from mock LLM",
        provider="openrouter",
        model="test-model",
    )

    mock_provider = MagicMock()
    mock_provider.generate.return_value = expected_response

    mock_create_provider.return_value = mock_provider

    client = LLMClient()

    response = client.generate("Hello")

    mock_provider.generate.assert_called_once_with(
        prompt="Hello",
        temperature=0.7,
    )

    assert response.content == "Hello from mock LLM"
    assert response.provider == "openrouter"


def test_llm_client_uses_injected_provider():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.5,
    )

    mock_provider = MagicMock()

    with patch("app.client.create_provider") as mock_factory:
        with patch("app.client.load_settings") as mock_settings:

            client = LLMClient(
                provider=mock_provider,
                settings=test_settings,
            )

    assert client.provider is mock_provider
    assert client.settings is test_settings

    mock_factory.assert_not_called()
    mock_settings.assert_not_called()

def test_llm_client_generate_with_injected_dependencies():

    test_settings = Settings(
        provider="groq",
        api_key="test-key",
        model="test-model",
        temperature=0.3,
    )

    expected_response = LLMResponse(
        content="Response from injected provider",
        provider="groq",
        model="test-model",
    )

    mock_provider = MagicMock()
    mock_provider.generate.return_value = expected_response

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    response = client.generate("Test DI")

    mock_provider.generate.assert_called_once_with(
        prompt="Test DI",
        temperature=0.3,
    )

    assert response is expected_response

def test_llm_client_close():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    client.close()

    mock_provider.close.assert_called_once()

def test_llm_client_rejects_invalid_prompt():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    with pytest.raises(ValueError):
        client.generate("   ")

    mock_provider.generate.assert_not_called()


def test_llm_client_rejects_invalid_temperature():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=3.0,
    )

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    with pytest.raises(ValueError):
        client.generate("Hello")

    mock_provider.generate.assert_not_called()




def test_llm_client_chat():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    messages = [
        {"role": "system", "content": "You are an AI engineer."},
        {"role": "user", "content": "Explain RAG."},
    ]

    expected_response = LLMResponse(
        content="RAG combines retrieval and generation.",
        provider="openrouter",
        model="test-model",
    )

    mock_provider = MagicMock()
    mock_provider.chat.return_value = expected_response

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    response = client.chat(messages)

    mock_provider.chat.assert_called_once_with(
        messages=messages,
        temperature=0.7,
    )

    assert response is expected_response


def test_llm_client_chat_with_multiple_messages():

    test_settings = Settings(
        provider="groq",
        api_key="test-key",
        model="test-model",
        temperature=0.5,
    )

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is RAG?"},
        {"role": "assistant", "content": "RAG is Retrieval-Augmented Generation."},
        {"role": "user", "content": "Give me an example."},
    ]

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    client.chat(messages)

    mock_provider.chat.assert_called_once_with(
        messages=messages,
        temperature=0.5,
    )


def test_llm_client_chat_rejects_invalid_messages():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    with pytest.raises(ValueError):
        client.chat([])

    mock_provider.chat.assert_not_called()


def test_llm_client_chat_rejects_invalid_temperature():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=3.0,
    )

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    messages = [
        {"role": "user", "content": "Hello"}
    ]

    with pytest.raises(ValueError):
        client.chat(messages)

    mock_provider.chat.assert_not_called()


def test_llm_client_structured():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    messages = [
        {"role": "user", "content": "Generate a user profile."}
    ]

    json_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
        },
        "required": ["name"],
        "additionalProperties": False,
    }

    expected_response = LLMResponse(
        content='{"name": "John"}',
        provider="openrouter",
        model="test-model",
    )

    mock_provider = MagicMock()
    mock_provider.structured.return_value = expected_response

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    response = client.structured(
        messages=messages,
        json_schema=json_schema,
        schema_name="user_profile",
    )

    mock_provider.structured.assert_called_once_with(
        messages=messages,
        json_schema=json_schema,
        schema_name="user_profile",
        temperature=0.7,
    )

    assert response is expected_response


def test_llm_client_structured_rejects_invalid_messages():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    with pytest.raises(ValueError):
        client.structured(
            messages=[],
            json_schema={"type": "object"},
            schema_name="test_schema",
        )

    mock_provider.structured.assert_not_called()


def test_llm_client_structured_rejects_invalid_json_schema():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    with pytest.raises(ValueError):
        client.structured(
            messages=[
                {"role": "user", "content": "Generate JSON."}
            ],
            json_schema={"type": "invalid_type"},
            schema_name="test_schema",
        )

    mock_provider.structured.assert_not_called()


def test_llm_client_structured_rejects_invalid_temperature():

    test_settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=3.0,
    )

    mock_provider = MagicMock()

    client = LLMClient(
        provider=mock_provider,
        settings=test_settings,
    )

    with pytest.raises(ValueError):
        client.structured(
            messages=[
                {"role": "user", "content": "Generate JSON."}
            ],
            json_schema={"type": "object"},
            schema_name="test_schema",
        )

    mock_provider.structured.assert_not_called()

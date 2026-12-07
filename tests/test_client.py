
from unittest.mock import MagicMock, patch

from app.client import LLMClient
from app.schemas import LLMResponse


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

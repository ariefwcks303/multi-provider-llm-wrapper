
from app.config import Settings
from app.factory import create_provider
from app.providers.openrouter import OpenRouterProvider
from app.providers.groq import GroqProvider


def test_factory_creates_openrouter_provider():
    settings = Settings(
        provider="openrouter",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    provider = create_provider(settings)

    assert isinstance(provider, OpenRouterProvider)


def test_factory_creates_groq_provider():
    settings = Settings(
        provider="groq",
        api_key="test-key",
        model="test-model",
        temperature=0.7,
    )

    provider = create_provider(settings)

    assert isinstance(provider, GroqProvider)

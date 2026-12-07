
from app.config import Settings
from app.providers.base import BaseProvider
from app.providers.openrouter import OpenRouterProvider
from app.providers.groq import GroqProvider


def create_provider(settings: Settings) -> BaseProvider:

    if settings.provider == "openrouter":
        return OpenRouterProvider(
            api_key=settings.api_key,
            model=settings.model,
        )

    elif settings.provider == "groq":
        return GroqProvider(
            api_key=settings.api_key,
            model=settings.model,
        )

    else:
        raise ValueError(
            f"Unsupported provider: {settings.provider}"
        )

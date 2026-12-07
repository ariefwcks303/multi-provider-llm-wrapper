
import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


@dataclass
class Settings:
    provider: str
    api_key: str
    model: str
    temperature: float


def load_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "openrouter").lower()

    if provider not in ["openrouter", "groq"]:
        raise ValueError(f"Unsupported provider: {provider}")

    api_key = os.getenv(f"{provider.upper()}_API_KEY")
    model = os.getenv(f"{provider.upper()}_MODEL")

    if not api_key:
        raise ValueError(f"Missing API key for {provider}")

    if not model:
        raise ValueError(f"Missing model for {provider}")

    try:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    except ValueError:
        raise ValueError("LLM_TEMPERATURE must be a valid number")

    if not 0 <= temperature <= 2:
        raise ValueError("Temperature must be between 0 and 2")

    return Settings(
        provider=provider,
        api_key=api_key,
        model=model,
        temperature=temperature,
    )

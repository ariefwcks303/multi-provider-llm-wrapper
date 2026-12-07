
from app.config import load_settings
from app.factory import create_provider
from app.schemas import LLMResponse


class LLMClient:

    def __init__(self):
        self.settings = load_settings()
        self.provider = create_provider(self.settings)

    def generate(self, prompt: str) -> LLMResponse:
        return self.provider.generate(
            prompt=prompt,
            temperature=self.settings.temperature,
        )

    def close(self):
        self.provider.close()
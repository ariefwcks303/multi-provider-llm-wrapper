
from app.config import Settings, load_settings
from app.factory import create_provider
from app.providers.base import BaseProvider
from app.schemas import LLMResponse, ChatMessage
from app.validation import (
    validate_prompt,
    validate_temperature,
    validate_messages,
    validate_json_schema,
    validate_schema_name,
)


class LLMClient:

    def __init__(
        self,
        provider: BaseProvider | None = None,
        settings: Settings | None = None,
    ):
        self.settings = (
            settings if settings is not None else load_settings()
        )

        self.provider = (
            provider
            if provider is not None
            else create_provider(self.settings)
        )

    def generate(self, prompt: str) -> LLMResponse:
        validate_prompt(prompt)
        validate_temperature(self.settings.temperature)

        return self.provider.generate(
            prompt=prompt,
            temperature=self.settings.temperature,
        )

    def chat(
        self,
        messages: list[ChatMessage],
    ) -> LLMResponse:

        validate_messages(messages)
        validate_temperature(self.settings.temperature)

        return self.provider.chat(
            messages=messages,
            temperature=self.settings.temperature,
        )

    def structured(
        self,
        messages: list[ChatMessage],
        json_schema: dict,
        schema_name: str,
    ) -> LLMResponse:

        validate_messages(messages)
        validate_temperature(self.settings.temperature)
        validate_json_schema(json_schema)
        validate_schema_name(schema_name)

        return self.provider.structured(
            messages=messages,
            json_schema=json_schema,
            schema_name=schema_name,
            temperature=self.settings.temperature,
        )

    def close(self):
        self.provider.close()

from typing import Iterator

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
    validate_top_p,
    validate_top_k,
    validate_max_tokens,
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

    def _resolve_generation_parameters(
        self,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> tuple[float, dict]:

        resolved_temperature = (
            temperature
            if temperature is not None
            else self.settings.temperature
        )

        validate_temperature(resolved_temperature)

        generation_params = {}

        if top_p is not None:
            validate_top_p(top_p)
            generation_params["top_p"] = top_p

        if top_k is not None:
            validate_top_k(top_k)
            generation_params["top_k"] = top_k

        if max_tokens is not None:
            validate_max_tokens(max_tokens)
            generation_params["max_tokens"] = max_tokens

        return resolved_temperature, generation_params

    def generate(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:

        validate_prompt(prompt)
        temperature, generation_params = (
            self._resolve_generation_parameters(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
            )
        )

        return self.provider.generate(
            prompt=prompt,
            temperature=temperature,
            **generation_params,
        )

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:

        validate_messages(messages)
        temperature, generation_params = (
            self._resolve_generation_parameters(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
            )
        )

        return self.provider.chat(
            messages=messages,
            temperature=temperature,
            **generation_params,
        )

    def structured(
        self,
        messages: list[ChatMessage],
        json_schema: dict,
        schema_name: str,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:

        validate_messages(messages)
        validate_json_schema(json_schema)
        validate_schema_name(schema_name)

        temperature, generation_params = (
            self._resolve_generation_parameters(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
            )
        )

        return self.provider.structured(
            messages=messages,
            json_schema=json_schema,
            schema_name=schema_name,
            temperature=temperature,
            **generation_params,
        )

    def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:

        validate_messages(messages)

        temperature, generation_params = (
            self._resolve_generation_parameters(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
            )
        )

        return self.provider.stream(
            messages=messages,
            temperature=temperature,
            **generation_params,
        )

    def close(self):
        self.provider.close()

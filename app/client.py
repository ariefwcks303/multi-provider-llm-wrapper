import time as time_module
from collections.abc import Callable
from typing import Iterator

from app.observability.metrics import MetricsCollector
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

class StreamInterruptedError(Exception):
    """Raised when a streaming response is closed before completion."""

class LLMClient:

    def __init__(
        self,
        provider: BaseProvider | None = None,
        settings: Settings | None = None,
        metrics_collector: MetricsCollector | None = None,
    ):
        self.settings = (
            settings if settings is not None else load_settings()
        )

        self.provider = (
            provider
            if provider is not None
            else create_provider(self.settings)
        )

        self.metrics_collector = (
            metrics_collector
            if metrics_collector is not None
            else MetricsCollector()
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

    def _execute_with_metrics(
        self,
        *,
        operation: str,
        callback: Callable[[], LLMResponse],
    ) -> LLMResponse:

        start_time = self.metrics_collector.start_timer()

        provider_name = getattr(
            self.provider, "provider_name", None
        )
        model_name = getattr(
            self.provider, "model", None
        )

        if not isinstance(provider_name, str):
            provider_name = self.settings.provider

        if not isinstance(model_name, str):
            model_name = self.settings.model

        try:
            response = callback()

        except Exception as error:
            self.metrics_collector.record(
                start_time=start_time,
                provider=provider_name,
                model=model_name,
                operation=operation,
                status="error",
                error_type=type(error).__name__,
            )
            raise

        self.metrics_collector.record(
            start_time=start_time,
            provider=provider_name,
            model=model_name,
            operation=operation,
            status="success",
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            total_tokens=response.total_tokens,
        )
        return response


    def _stream_with_metrics(
        self,
        iterator: Iterator[str],
    ) -> Iterator[str]:

        start_time = self.metrics_collector.start_timer()
        first_token_time = None

        provider_name = getattr(
            self.provider, "provider_name", None
        )
        model_name = getattr(
            self.provider, "model", None
        )

        if not isinstance(provider_name, str):
            provider_name = self.settings.provider

        if not isinstance(model_name, str):
            model_name = self.settings.model

        try:
            for chunk in iterator:

                if first_token_time is None:
                    first_token_time = time_module.perf_counter()

                yield chunk

        except GeneratorExit:
            ttft_ms = (
                (first_token_time - start_time) * 1000
                if first_token_time is not None
                else None
            )

            self.metrics_collector.record(
                start_time=start_time,
                provider=provider_name,
                model=model_name,
                operation="stream",
                status="error",
                error_type="StreamInterruptedError",
                ttft_ms=ttft_ms,
            )

            raise

        except Exception as error:
            ttft_ms = (
                (first_token_time - start_time) * 1000
                if first_token_time is not None
                else None
            )

            self.metrics_collector.record(
                start_time=start_time,
                provider=provider_name,
                model=model_name,
                operation="stream",
                status="error",
                error_type=type(error).__name__,
                ttft_ms=ttft_ms,
            )
            raise

        else:
            ttft_ms = (
                (first_token_time - start_time) * 1000
                if first_token_time is not None
                else None
            )

            self.metrics_collector.record(
                start_time=start_time,
                provider=provider_name,
                model=model_name,
                operation="stream",
                status="success",
                ttft_ms=ttft_ms,
        )
        finally:
            close = getattr(iterator, "close", None)

            if callable(close):
                close()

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

        return self._execute_with_metrics(
            operation="generate",
            callback=lambda: self.provider.generate(
                prompt=prompt,
                temperature=temperature,
                **generation_params,
            ),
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

        return self._execute_with_metrics(
            operation="chat",
            callback=lambda: self.provider.chat(
                messages=messages,
                temperature=temperature,
                **generation_params,
            ),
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

        return self._execute_with_metrics(
            operation="structured",
            callback=lambda: self.provider.structured(
                messages=messages,
                json_schema=json_schema,
                schema_name=schema_name,
                temperature=temperature,
                **generation_params,
            ),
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

        iterator = self.provider.stream(
            messages=messages,
            temperature=temperature,
            **generation_params,
        )

        return self._stream_with_metrics(iterator=iterator)

    def close(self):
        self.provider.close()

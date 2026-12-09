
import json
from typing import Iterator

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from openai import (
    OpenAI,
    OpenAIError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
    APIConnectionError,
)

from app.exceptions import (
    LLMAuthenticationError,
    LLMConnectionError,
    LLMModelNotFoundError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMRefusalError,
    LLMIncompleteResponseError,
    LLMInvalidStructuredOutputError,
    LLMContentFilterError,
)

from app.providers.base import BaseProvider
from app.schemas import LLMResponse, ChatMessage
from app.validation import (
    validate_messages,
    validate_temperature,
    validate_top_p,
    validate_top_k,
    validate_max_tokens,
    validate_json_schema,
    validate_schema_name,
)


class OpenAICompatibleProvider(BaseProvider):

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        provider_name: str,
    ):
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=30.0,
            max_retries=2,
        )

        self.model = model
        self.provider_name = provider_name

    def _extract_token_usage(self, usage) -> dict:
        if usage is None:
            return {
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
            }

        prompt_tokens = usage.prompt_tokens
        completion_tokens = usage.completion_tokens
        total_tokens = usage.total_tokens

        if (
            total_tokens is None
            and prompt_tokens is not None
            and completion_tokens is not None
        ):
            total_tokens = prompt_tokens + completion_tokens

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

    def chat(
        self,
        messages: list[ChatMessage],
        temperature: float,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:

        validate_messages(messages)
        validate_temperature(temperature)

        if top_p is not None:
            validate_top_p(top_p)

        if top_k is not None:
            validate_top_k(top_k)

        if max_tokens is not None:
            validate_max_tokens(max_tokens)

        request_params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        if top_p is not None:
            request_params["top_p"] = top_p

        if max_tokens is not None:
            request_params["max_tokens"] = max_tokens

        if top_k is not None:
            request_params["extra_body"] = {
                "top_k": top_k,
            }


        try:
            result = self.client.chat.completions.create(
                **request_params
            )

            if not result.choices:
                raise LLMProviderError(
                    f"{self.provider_name} returned no response choices"
                )

            content = result.choices[0].message.content

            if content is None:
                raise LLMProviderError(
                    f"{self.provider_name} returned empty content"
                )

            token_usage = self._extract_token_usage(result.usage)

            return LLMResponse(
                content=content,
                provider=self.provider_name,
                model=self.model,
                prompt_tokens=token_usage["prompt_tokens"],
                completion_tokens=token_usage["completion_tokens"],
                total_tokens=token_usage["total_tokens"],
            )

        except APITimeoutError as error:
            raise LLMTimeoutError(
                f"{self.provider_name} request timed out"
            ) from error

        except AuthenticationError as error:
            raise LLMAuthenticationError(
                f"{self.provider_name} authentication failed"
            ) from error

        except NotFoundError as error:
            raise LLMModelNotFoundError(
                f"{self.provider_name} model or endpoint not found"
            ) from error

        except RateLimitError as error:
            raise LLMRateLimitError(
                f"{self.provider_name} rate limit exceeded"
            ) from error

        except APIConnectionError as error:
            raise LLMConnectionError(
                f"{self.provider_name} connection failed"
            ) from error

        except OpenAIError as error:
            raise LLMProviderError(
                f"{self.provider_name} API error: {error}"
            ) from error

    def structured(
        self,
        messages: list[ChatMessage],
        json_schema: dict,
        schema_name: str,
        temperature: float,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:

        # 1. Validate input
        validate_messages(messages)
        validate_temperature(temperature)
        validate_json_schema(json_schema)
        validate_schema_name(schema_name)

        if top_p is not None:
            validate_top_p(top_p)

        if top_k is not None:
            validate_top_k(top_k)

        if max_tokens is not None:
            validate_max_tokens(max_tokens)

        try:
            # 2. Build request parameters
            response_params = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": json_schema,
                    },
                },
            }

            if top_p is not None:
                response_params["top_p"] = top_p

            if top_k is not None:
                response_params["extra_body"] = {"top_k": top_k}

            if max_tokens is not None:
                response_params["max_tokens"] = max_tokens


            # 3. Send Structured output request
            result = self.client.chat.completions.create(**response_params)

            # 4. Validate provider response
            if not result.choices:
                raise LLMProviderError(
                    f"{self.provider_name} returned no response choices"
                )

            choice = result.choices[0]
            message = choice.message


            # 5. Handle model refusal
            if message.refusal:
                raise LLMRefusalError(
                    f"Model refused structured output: {message.refusal}"
                )

            # 6. Handle generation termination
            if choice.finish_reason == "length":
                raise LLMIncompleteResponseError(
                    "Structured output generation was incomplete"
                )

            if choice.finish_reason == "content_filter":
                raise LLMContentFilterError(
                    "Structured output was blocked by the provider content filter"
                )

            if choice.finish_reason != "stop":
                raise LLMInvalidStructuredOutputError(
                    f"Unexpected generation finish reason: {choice.finish_reason}"
                )

            # 7. Extract content
            content = message.content

            if not content:
                raise LLMInvalidStructuredOutputError(
                    "Structured output content is empty"
                )

            # 8. Parse JSON
            try:
                parsed_content = json.loads(content)
            except json.JSONDecodeError as error:
                raise LLMInvalidStructuredOutputError(
                    "Provider returned invalid JSON"
                ) from error

            # 9. Validate JSON against schema
            try:
                Draft202012Validator(json_schema).validate(parsed_content)
            except ValidationError as error:
                raise LLMInvalidStructuredOutputError(
                    "Structured output does not match JSON Schema: "
                    f"{error.message}"
                ) from error

            # 10. Build standardized response
            token_usage = self._extract_token_usage(result.usage)

            return LLMResponse(
                content=content,
                provider=self.provider_name,
                model=self.model,
                prompt_tokens=token_usage["prompt_tokens"],
                completion_tokens=token_usage["completion_tokens"],
                total_tokens=token_usage["total_tokens"],
            )

        except APITimeoutError as error:
            raise LLMTimeoutError(
                f"{self.provider_name} request timed out"
            ) from error

        except AuthenticationError as error:
            raise LLMAuthenticationError(
                f"{self.provider_name} authentication failed"
            ) from error

        except NotFoundError as error:
            raise LLMModelNotFoundError(
                f"{self.provider_name} model or endpoint not found"
            ) from error

        except RateLimitError as error:
            raise LLMRateLimitError(
                f"{self.provider_name} rate limit exceeded"
            ) from error

        except APIConnectionError as error:
            raise LLMConnectionError(
                f"{self.provider_name} connection failed"
            ) from error

        except OpenAIError as error:
            raise LLMProviderError(
                f"{self.provider_name} API error: {error}"
            ) from error

    def stream(
        self,
        messages: list[ChatMessage],
        temperature: float,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:

        # 1. Validate input parameters
        validate_messages(messages)
        validate_temperature(temperature)

        if top_p is not None:
            validate_top_p(top_p)

        if top_k is not None:
            validate_top_k(top_k)

        if max_tokens is not None:
            validate_max_tokens(max_tokens)

        response_stream = None

        try:
            # Build request parameters
            request_params = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
            }
            if top_p is not None:
                request_params["top_p"] = top_p
            if top_k is not None:
                request_params["extra_body"] = {"top_k": top_k}
            if max_tokens is not None:
                request_params["max_tokens"] = max_tokens

            # Request streaming response from provider
            response_stream = self.client.chat.completions.create(
                **request_params
            )

            # 4. Process streaming chunks
            for chunk in response_stream:
                if not chunk.choices:
                    continue

                content = chunk.choices[0].delta.content

                if content is not None:
                    yield content

        except APITimeoutError as error:
            raise LLMTimeoutError(
                f"{self.provider_name} request timed out"
            ) from error

        except AuthenticationError as error:
            raise LLMAuthenticationError(
                f"{self.provider_name} authentication failed"
            ) from error

        except NotFoundError as error:
            raise LLMModelNotFoundError(
                f"{self.provider_name} model or endpoint not found"
            ) from error

        except RateLimitError as error:
            raise LLMRateLimitError(
                f"{self.provider_name} rate limit exceeded"
            ) from error

        except APIConnectionError as error:
            raise LLMConnectionError(
                f"{self.provider_name} connection failed"
            ) from error

        except OpenAIError as error:
            raise LLMProviderError(
                f"{self.provider_name} API error: {error}"
            ) from error

        finally:
            if response_stream is not None:
                response_stream.close()

    def close(self):
        self.client.close()

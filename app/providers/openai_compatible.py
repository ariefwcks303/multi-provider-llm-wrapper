
from openai import (
    OpenAI,
    OpenAIError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    RateLimitError,
    APIConnectionError,
)

from app.providers.base import BaseProvider
from app.schemas import LLMResponse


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

    def generate(
        self,
        prompt: str,
        temperature: float,
    ) -> LLMResponse:

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string")

        try:
            result = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
            )

            if not result.choices:
                raise RuntimeError(
                    "Provider returned no response choices"
                )

            content = result.choices[0].message.content

            if content is None:
                raise RuntimeError(
                    "Provider returned empty content"
                )

            usage = result.usage

            return LLMResponse(
                content=content,
                provider=self.provider_name,
                model=self.model,
                prompt_tokens=(
                    usage.prompt_tokens if usage else None
                ),
                completion_tokens=(
                    usage.completion_tokens if usage else None
                ),
                total_tokens=(
                    usage.total_tokens if usage else None
                ),
            )

        except APITimeoutError as error:
            raise RuntimeError(
                f"{self.provider_name} request timed out"
            ) from error

        except AuthenticationError as error:
            raise RuntimeError(
                f"{self.provider_name} authentication failed"
            ) from error

        except NotFoundError as error:
            raise RuntimeError(
                f"{self.provider_name} model or endpoint not found"
            ) from error

        except RateLimitError as error:
            raise RuntimeError(
                f"{self.provider_name} rate limit exceeded"
            ) from error

        except APIConnectionError as error:
            raise RuntimeError(
                f"{self.provider_name} connection failed"
            ) from error

        except OpenAIError as error:
            raise RuntimeError(
                f"{self.provider_name} API error: {error}"
            ) from error

    def close(self):
        self.client.close()


from abc import ABC, abstractmethod
from typing import Iterator

from app.schemas import LLMResponse, ChatMessage
from app.validation import validate_prompt


class BaseProvider(ABC):

    @abstractmethod
    def chat(
        self,
        messages: list[ChatMessage],
        temperature: float,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        pass

    @abstractmethod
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
        pass

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        temperature: float,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        pass

    def generate(
        self,
        prompt: str,
        temperature: float,
        *,
        top_p: float | None = None,
        top_k: int | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:

        validate_prompt(prompt)

        return self.chat(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
        )

    @abstractmethod
    def close(self):
        pass


from abc import ABC, abstractmethod
from typing import Iterator

from app.schemas import LLMResponse, ChatMessage
from app.validation import validate_prompt


class BaseProvider(ABC):

    @abstractmethod
    def chat(
        self,
        messages: list[ChatMessage],
        temperature: float
    ) -> LLMResponse:
        pass

    @abstractmethod
    def structured(
        self,
        messages: list[ChatMessage],
        json_schema: dict,
        schema_name: str,
        temperature: float
    ) -> LLMResponse:
        pass

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        temperature: float
    ) -> Iterator[str]:
        pass

    def generate(
        self,
        prompt: str,
        temperature: float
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
        )

    @abstractmethod
    def close(self):
        pass

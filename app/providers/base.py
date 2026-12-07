
from abc import ABC, abstractmethod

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

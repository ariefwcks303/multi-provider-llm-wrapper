from abc import ABC, abstractmethod

from app.schemas import LLMResponse


class BaseProvider(ABC):

    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float
    ) -> LLMResponse:
        pass

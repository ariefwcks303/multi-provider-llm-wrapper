from dataclasses import dataclass
from typing import Optional, TypedDict, Literal

class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str



@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

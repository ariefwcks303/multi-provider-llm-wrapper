
from dataclasses import dataclass
from typing import Literal


@dataclass
class RequestMetrics:
    request_id: str
    provider: str
    model: str
    operation: str
    status: Literal["success", "error"]
    latency_ms: float
    error_type: str | None = None
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

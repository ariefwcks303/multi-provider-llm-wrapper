
import time
import uuid
from typing import Literal

from app.observability.models import RequestMetrics


class MetricsCollector:

    def __init__(self):
        self._records: list[RequestMetrics] = []

    def start_timer(self) -> float:
        return time.perf_counter()

    def record(
        self,
        *,
        start_time: float,
        provider: str,
        model: str,
        operation: str,
        status: Literal["success", "error"],
        error_type: str | None = None,
        ttft_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
    ) -> RequestMetrics:

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        metrics = RequestMetrics(
            request_id=str(uuid.uuid4()),
            provider=provider,
            model=model,
            operation=operation,
            status=status,
            latency_ms=latency_ms,
            error_type=error_type,
            ttft_ms=ttft_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        self._records.append(metrics)

        return metrics

    def get_records(self) -> list[RequestMetrics]:
        return self._records.copy()

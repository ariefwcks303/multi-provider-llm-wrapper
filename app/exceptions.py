
class LLMWrapperError(Exception):
    """Base exception for all LLM Wrapper errors."""


class LLMAuthenticationError(LLMWrapperError):
    """Raised when provider authentication fails."""


class LLMRateLimitError(LLMWrapperError):
    """Raised when provider rate limits are exceeded."""


class LLMTimeoutError(LLMWrapperError):
    """Raised when a provider request times out."""


class LLMConnectionError(LLMWrapperError):
    """Raised when connection to a provider fails."""


class LLMModelNotFoundError(LLMWrapperError):
    """Raised when the requested model is unavailable."""


class LLMProviderError(LLMWrapperError):
    """Raised when a provider returns an unexpected error."""

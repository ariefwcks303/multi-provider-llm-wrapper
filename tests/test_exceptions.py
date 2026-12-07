
import pytest

from app.exceptions import (
    LLMWrapperError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMModelNotFoundError,
    LLMProviderError,
)


@pytest.mark.parametrize(
    "exception_class",
    [
        LLMAuthenticationError,
        LLMRateLimitError,
        LLMTimeoutError,
        LLMConnectionError,
        LLMModelNotFoundError,
        LLMProviderError,
    ],
)
def test_all_exceptions_inherit_from_base(exception_class):
    assert issubclass(exception_class, LLMWrapperError)


def test_base_exception_inherits_from_exception():
    assert issubclass(LLMWrapperError, Exception)


def test_specific_exception_can_be_caught_by_base():
    with pytest.raises(LLMWrapperError):
        raise LLMRateLimitError("Rate limit exceeded")

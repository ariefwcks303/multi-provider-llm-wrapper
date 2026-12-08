from app.schemas import ChatMessage
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

def validate_prompt(prompt: str) -> None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string")


def validate_temperature(temperature: float) -> None:
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not 0 <= temperature <= 2
    ):
        raise ValueError(
            "Temperature must be a number between 0 and 2"
        )


def validate_top_p(top_p: float) -> None:
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not 0 < top_p <= 1
    ):
        raise ValueError(
            "Top-p must be a number greater than 0 and at most 1"
        )


def validate_top_k(top_k: int) -> None:
    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k < 1
    ):
        raise ValueError(
            "Top-k must be a positive integer"
        )


def validate_max_tokens(max_tokens: int) -> None:
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens < 1
    ):
        raise ValueError(
            "Max tokens must be a positive integer"
        )


def validate_messages(messages: list[ChatMessage]) -> None:

    if not isinstance(messages, list) or not messages:
        raise ValueError("Messages must be a non-empty list")

    allowed_roles = {"system", "user", "assistant"}

    for index, message in enumerate(messages):

        if not isinstance(message, dict):
            raise ValueError(
                f"Message at index {index} must be a dictionary"
            )

        role = message.get("role")
        content = message.get("content")

        if not isinstance(role, str) or role not in allowed_roles:
            raise ValueError(
                f"Invalid role at index {index}: {role}"
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Content at index {index} must be a non-empty string"
            )

def validate_json_schema(json_schema: dict) -> None:
    """
    Validate JSON Schema syntax against Draft 2020-12.

    Note:
        This validates standard JSON Schema correctness.
        It does not guarantee compatibility with every
        provider's Structured Outputs implementation.
    """

    if not isinstance(json_schema, dict):
        raise ValueError("JSON Schema must be a dictionary")

    try:
        Draft202012Validator.check_schema(json_schema)

    except SchemaError as error:
        raise ValueError(
            f"Invalid JSON Schema: {error.message}"
        ) from error

def validate_schema_name(schema_name: str) -> None:

    if (
        not isinstance(schema_name, str)
        or not schema_name.strip()
    ):
        raise ValueError(
            "Schema name must be a non-empty string"
        )

    if len(schema_name) > 64:
        raise ValueError(
            "Schema name must not exceed 64 characters"
        )
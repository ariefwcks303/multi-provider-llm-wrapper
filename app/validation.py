from app.schemas import ChatMessage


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
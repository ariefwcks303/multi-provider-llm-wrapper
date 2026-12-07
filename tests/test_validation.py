import pytest
from app.validation import validate_messages


from app.validation import (
    validate_prompt,
    validate_temperature,
)


@pytest.mark.parametrize(
    "prompt",
    [
        "Hello",
        "Build an AI system",
        "123",
    ],
)
def test_validate_prompt_accepts_valid_input(prompt):
    validate_prompt(prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "   ",
        "\n",
        None,
        123,
    ],
)
def test_validate_prompt_rejects_invalid_input(prompt):
    with pytest.raises(ValueError):
        validate_prompt(prompt)


@pytest.mark.parametrize(
    "temperature",
    [
        0,
        0.7,
        1,
        2,
    ],
)
def test_validate_temperature_accepts_valid_input(temperature):
    validate_temperature(temperature)


@pytest.mark.parametrize(
    "temperature",
    [
        -0.1,
        2.1,
        "0.7",
        None,
        True,
        False,
    ],
)
def test_validate_temperature_rejects_invalid_input(temperature):
    with pytest.raises(ValueError):
        validate_temperature(temperature)




def test_validate_messages_success():
    messages = [
        {"role": "system", "content": "You are an AI engineer."},
        {"role": "user", "content": "Explain RAG."},
        {"role": "assistant", "content": "RAG combines retrieval and generation."},
    ]

    validate_messages(messages)


@pytest.mark.parametrize(
    "messages",
    [
        [],
        None,
        "invalid",
    ],
)
def test_validate_messages_invalid_input(messages):
    with pytest.raises(ValueError):
        validate_messages(messages)


def test_validate_messages_invalid_message_type():
    with pytest.raises(ValueError):
        validate_messages(["invalid"])


def test_validate_messages_invalid_role():
    messages = [
        {"role": "tool", "content": "Some result"}
    ]

    with pytest.raises(ValueError):
        validate_messages(messages)


def test_validate_messages_empty_content():
    messages = [
        {"role": "user", "content": " "}
    ]

    with pytest.raises(ValueError):
        validate_messages(messages)
import pytest

from app.validation import (
    validate_prompt,
    validate_temperature,
    validate_messages,
    validate_json_schema,
    validate_schema_name,
    validate_top_p,
    validate_top_k,
    validate_max_tokens,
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


@pytest.mark.parametrize(
    "top_p",
    [0.01, 0.5, 0.9, 1],
)
def test_validate_top_p_accepts_valid_input(top_p):
    validate_top_p(top_p)


@pytest.mark.parametrize(
    "top_p",
    [0, -0.1, 1.1, "0.9", None, True, False],
)
def test_validate_top_p_rejects_invalid_input(top_p):
    with pytest.raises(ValueError):
        validate_top_p(top_p)


@pytest.mark.parametrize(
    "top_k",
    [1, 10, 40, 100],
)
def test_validate_top_k_accepts_valid_input(top_k):
    validate_top_k(top_k)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, "40", None, True, False],
)
def test_validate_top_k_rejects_invalid_input(top_k):
    with pytest.raises(ValueError):
        validate_top_k(top_k)


@pytest.mark.parametrize(
    "max_tokens",
    [1, 100, 500, 4000],
)
def test_validate_max_tokens_accepts_valid_input(max_tokens):
    validate_max_tokens(max_tokens)


@pytest.mark.parametrize(
    "max_tokens",
    [0, -1, 1.5, "500", None, True, False],
)
def test_validate_max_tokens_rejects_invalid_input(max_tokens):
    with pytest.raises(ValueError):
        validate_max_tokens(max_tokens)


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


def test_validate_json_schema_accepts_valid_schema():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name", "age"],
        "additionalProperties": False,
    }

    validate_json_schema(schema)


def test_validate_json_schema_rejects_non_dictionary():
    with pytest.raises(
        ValueError,
        match="JSON Schema must be a dictionary",
    ):
        validate_json_schema("invalid")


def test_validate_json_schema_rejects_invalid_schema():
    schema = {
        "type": "invalid_type"
    }

    with pytest.raises(
        ValueError,
        match="Invalid JSON Schema",
    ):
        validate_json_schema(schema)


def test_validate_json_schema_accepts_empty_schema():
    validate_json_schema({})



def test_validate_schema_name_accepts_valid_name():
    validate_schema_name("candidate_profile")


def test_validate_schema_name_rejects_empty_name():
    with pytest.raises(
        ValueError,
        match="Schema name must be a non-empty string",
    ):
        validate_schema_name("   ")


@pytest.mark.parametrize(
    "schema_name",
    [
        None,
        123,
        "",
    ],
)
def test_validate_schema_name_rejects_invalid_type(schema_name):
    with pytest.raises(ValueError):
        validate_schema_name(schema_name)


def test_validate_schema_name_rejects_name_over_64_characters():
    schema_name = "a" * 65

    with pytest.raises(
        ValueError,
        match="Schema name must not exceed 64 characters",
    ):
        validate_schema_name(schema_name)


def test_validate_schema_name_accepts_64_characters():
    validate_schema_name("a" * 64)
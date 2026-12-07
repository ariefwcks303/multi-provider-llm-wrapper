import pytest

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
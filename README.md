# Multi-Provider LLM Wrapper

A lightweight Python wrapper that provides a unified interface for interacting with multiple Large Language Model (LLM) providers through OpenAI-compatible APIs.

The project currently supports **OpenRouter** and **Groq**, allowing applications to switch providers through environment-based configuration without changing application-level code.

## 1. Project Overview

Integrating multiple LLM providers often requires handling different API endpoints, configurations, and response formats.

This project addresses that problem by introducing a shared provider abstraction and a normalized response schema.

The goal is to demonstrate fundamental AI engineering practices, including modular architecture, abstraction, configuration management, error handling, testing, and API integration.


## 2. Key Features

- Unified interface for multiple LLM providers.
- OpenRouter and Groq integration.
- OpenAI-compatible API client.
- Environment-based provider selection.
- Dependency injection for flexible client initialization.
- Unified chat completion interface.
- Streaming response support.
- Structured Output using JSON Schema.
- Normalized LLM response schema.
- Configurable generation temperature.
- Application-level exception handling.
- Input and JSON Schema validation.
- Unit and integration testing.
- Secure API key management through environment variables.


## 3. Architecture

```text
Application
     |
     v
LLMClient
     |
     v
Provider Factory
     |
     +-------------------+
     |                   |
     v                   v
OpenRouterProvider   GroqProvider
     |                   |
     +---------+---------+
               |
               v
   OpenAICompatibleProvider
               |
               v
       External LLM APIs
               |
               v
        LLMResponse
```

### Design Principles

- **Abstraction:** Providers implement a common interface through `BaseProvider`.
- **Factory Pattern:** Provider instantiation is centralized in `create_provider()`.
- **Code Reusability:** Shared API communication logic is implemented in `OpenAICompatibleProvider`.
- **Normalization:** Provider responses are converted into a consistent `LLMResponse` schema.
- **Separation of Concerns:** Configuration, provider logic, client orchestration, and response schemas are separated into dedicated modules.

## 4. Project Structure

```text
LLM-Wrapper/
├── app/
│   ├── __init__.py
│   ├── client.py
│   ├── config.py
│   ├── exception.py
│   ├── factory.py
│   ├── schemas.py
│   ├── validation.py
│   └── providers/
│       ├── __init__.py
│       ├── base.py
│       ├── openai_compatible.py
│       ├── openrouter.py
│       └── groq.py
├── tests/
│   ├── test_base_provider.py
│   ├── test_client.py
│   ├── test_config.py
│   ├── test_factory.py
│   ├── test_integration.py
│   └── test_provider.py
│   └── test_stuctured.py
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## 5. Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenAI Python SDK | API communication |
| OpenRouter | LLM provider |
| Groq | LLM provider |
| python-dotenv | Environment configuration |
| pytest | Automated testing |
| pytest-cov | Test coverage |

## 6. Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd LLM-Wrapper
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 7. Environment Configuration

Create a `.env` file in the project root using `.env.example` as a template.

Example:

```env
LLM_PROVIDER=openrouter

OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=your_available_model

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_available_model

LLM_TEMPERATURE=0.7
```

Replace the placeholder values with your own API credentials and model identifiers.

**Security:** Never commit `.env` or expose API keys in source code or public repositories.

Check each provider's current pricing, free-tier availability, and usage limits before making API requests.

## 8. Usage

### 8.1 Initialize the Client

Initialize the unified LLM client:

```python
from app.client import LLMClient

client = LLMClient()
```

The client automatically loads provider configuration from environment variables.

Always close the client after use to release underlying resources:

```python
client.close()
```

### 8.2 Basic Text Generation

Use `generate()` for simple prompt-based text generation.

```python
try:
    response = client.generate(
        "Explain what Retrieval-Augmented Generation is."
    )

    print("Provider:", response.provider)
    print("Model:", response.model)
    print("Response:", response.content)
    print("Total Tokens:", response.total_tokens)

finally:
    client.close()
```

### 8.3 Chat Completion

Use `chat()` to send a sequence of messages with different roles.

```python
messages = [
    {
        "role": "system",
        "content": "You are a helpful AI engineering assistant."
    },
    {
        "role": "user",
        "content": "Explain the difference between RAG and fine-tuning."
    }
]

try:
    response = client.chat(messages)

    print("Response:", response.content)
    print("Provider:", response.provider)
    print("Model:", response.model)

finally:
    client.close()
```

Supported message roles:

- `system`
- `user`
- `assistant`

### 8.4 Streaming Responses

Use `stream()` to receive generated text incrementally instead of waiting for the complete response.

```python
messages = [
    {
        "role": "user",
        "content": "Explain how an LLM generates a response."
    }
]

try:
    for chunk in client.stream(messages):
        print(chunk, end="", flush=True)

    print()

finally:
    client.close()
```

Streaming is useful for applications that need to display generated text progressively.

### 8.5 Structured Output

Use `structured()` when the application requires responses that follow a predefined JSON Schema.

Define the expected output structure:

```python
user_schema = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string"
        },
        "role": {
            "type": "string"
        }
    },
    "required": ["name", "role"],
    "additionalProperties": False
}
```

Send the request using the structured output interface:

```python
messages = [
    {
        "role": "user",
        "content": "Create a fictional AI Engineer profile."
    }
]

try:
    response = client.structured(
        messages=messages,
        json_schema=user_schema,
        schema_name="user_profile"
    )

    print("Structured Response:", response.content)
    print("Provider:", response.provider)
    print("Model:", response.model)

finally:
    client.close()
```

The response content is returned as a JSON string through `LLMResponse.content`.

Structured Output validates the generated JSON against the supplied schema. However, JSON Schema compatibility depends on the provider and underlying model.

### 8.6 Switching Providers

The wrapper supports switching between OpenRouter and Groq through environment-based configuration.

Update `LLM_PROVIDER` in `.env`:

```env
LLM_PROVIDER=groq
```

Or:

```env
LLM_PROVIDER=openrouter
```

No application-level code changes are required when switching between supported providers.
## 9. Testing

Run unit tests:

```bash
python -m pytest -v -m "not integration"
```

Run integration tests:

```bash
python -m pytest -v -s -m integration
```

Run unit tests with coverage:

```bash
python -m pytest --cov=app --cov-report=term-missing -m "not integration"
```

Integration tests make real external API requests and may consume provider quota. Unit tests use mocks and do not require external API calls.

## 10. Error Handling

The shared provider implementation handles common API failures, including:

- Authentication errors
- Rate limits
- Request timeouts
- Connection failures
- Model or endpoint errors
- General API errors

Errors are translated into application-level runtime exceptions while preserving their original causes.

## 11. Current Limitations

This project focuses on a synchronous, OpenAI-compatible
multi-provider abstraction.

The following capabilities are not currently implemented:

- Automatic provider fallback.
- Intelligent model routing.
- Load balancing.
- Asynchronous API calls.
- Conversation memory management.
- RAG and agent orchestration.
- Distributed deployment.
- Provider-specific capability discovery.
- Unified cost estimation across providers.

Structured Output compatibility may vary depending on
the provider and underlying model. Validating a JSON Schema
against the Draft 2020-12 specification does not guarantee
that every provider or model supports the schema.

## 12. Future Improvements

Potential extensions include:

- Token usage and latency observability.
- Request logging and cost estimation.
- Retry mechanisms and error recovery.
- Automatic provider fallback.
- Intelligent model routing.
- Asynchronous provider interface.
- Additional LLM provider integrations.
- More comprehensive integration testing.

---

**Project Status:** v1.2 — Advanced LLM Interface

**Completed:**
- v1.0 — Multi-Provider Foundation
- v1.1 — Engineering Hardening
- v1.2 — Chat Messages
- v1.2 — Streaming
- v1.2 — Structured Output

**Next:** v1.2 — Generation Parameters

**Long-term Direction:** Production-oriented multi-provider LLM abstraction layer.

**Focus:** Multi-provider abstraction, modular architecture, API integration, and testing.
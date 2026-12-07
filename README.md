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
- Normalized LLM response schema.
- API error handling.
- Configurable temperature.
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
│   ├── factory.py
│   ├── schemas.py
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

Initialize the unified client:

```python
from app.client import LLMClient

client = LLMClient()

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

To switch providers, update `LLM_PROVIDER` in `.env`:

```env
LLM_PROVIDER=groq
```

No application-level code changes are required.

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

This project intentionally maintains a small scope.

It does not currently implement:

- Streaming responses
- Automatic provider fallback
- Intelligent model routing
- Load balancing
- Asynchronous API calls
- Conversation memory
- RAG or agent workflows
- Distributed deployment

## 12. Future Improvements

Potential extensions include:

- Streaming support
- Structured application-level exceptions
- Dependency injection
- Async provider interface
- Additional LLM providers
- Request and token usage observability
- More comprehensive integration testing

---

**Project Status:** v1.0 — Initial implementation

**Focus:** Multi-provider abstraction, modular architecture, API integration, and testing.
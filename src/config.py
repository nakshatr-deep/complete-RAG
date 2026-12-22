"""Environment loading and LLM client helpers for Complete RAG scripts."""

import os
from pathlib import Path
from typing import Dict, List, Optional

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


def load_env() -> None:
    """Load environment variables from a .env file at the repository root if present."""
    if load_dotenv is not None:
        env_path = Path(__file__).resolve().parent.parent / ".env"
        load_dotenv(dotenv_path=env_path, override=False)


def require_env(var_name: str, setup_hint: str = "") -> str:
    """Return a required environment variable or raise a clear setup error."""
    load_env()
    value = os.environ.get(var_name, "").strip()
    if not value or value.startswith("your_"):
        hint = f" {setup_hint}" if setup_hint else ""
        raise EnvironmentError(
            f"Missing {var_name}. Copy .env.example to .env and set {var_name}.{hint}"
        )
    return value


def get_openai_client():
    """Create a standard OpenAI client using OPENAI_API_KEY."""
    from openai import OpenAI

    api_key = require_env("OPENAI_API_KEY", "Get a key at https://platform.openai.com")
    return OpenAI(api_key=api_key)


def get_openrouter_client():
    """Create an OpenAI-compatible client pointed at OpenRouter."""
    from openai import OpenAI

    api_key = require_env("OPENROUTER_API_KEY", "Get a key at https://openrouter.ai")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def get_llm_client_and_model(
    prefer_openrouter: bool = False,
    default_openai_model: str = "gpt-4o-mini",
    default_openrouter_model: Optional[str] = None,
):
    """Return an (OpenAI-compatible client, model_name) pair using whichever key is configured."""
    load_env()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    oai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    or_model = default_openrouter_model or os.environ.get(
        "OPENROUTER_MODEL", "qwen/qwen3.5-122b-a10b"
    )

    has_or = bool(or_key and not or_key.startswith("your_"))
    has_oai = bool(oai_key and not oai_key.startswith("your_"))

    if prefer_openrouter and has_or:
        return get_openrouter_client(), or_model
    if has_oai and not prefer_openrouter:
        return get_openai_client(), default_openai_model
    if has_or:
        return get_openrouter_client(), or_model
    if has_oai:
        return get_openai_client(), default_openai_model

    raise EnvironmentError(
        "No LLM API key found. Copy .env.example to .env and set either "
        "OPENAI_API_KEY or OPENROUTER_API_KEY."
    )


def get_anthropic_client():
    """Create an Anthropic client using ANTHROPIC_API_KEY."""
    from anthropic import Anthropic

    api_key = require_env("ANTHROPIC_API_KEY", "Get a key at https://console.anthropic.com")
    return Anthropic(api_key=api_key)


def chat_completion(
    client,
    messages: List[Dict[str, str]],
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> str:
    """Execute a chat completion call and return the assistant message text."""
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""

"""
LLM configuration with support for multiple providers.
Swap providers by changing the PROVIDER env var.
"""
import os
from typing import Dict, Any


def get_llm_config(provider: str = None) -> Dict[str, Any]:
    """Return an AutoGen-compatible llm_config for the chosen provider."""
    provider = provider or os.environ.get("PROVIDER", "openai")

    if provider == "openai":
        return {
            "config_list": [
                {
                    "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                    "api_key": os.environ["OPENAI_API_KEY"],
                }
            ],
            "temperature": 0.2,
            "timeout": 120,
            "cache_seed": 42,  # deterministic re-runs
        }

    if provider == "anthropic":
        return {
            "config_list": [
                {
                    "model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
                    "api_key": os.environ["ANTHROPIC_API_KEY"],
                    "api_type": "anthropic",
                }
            ],
            "temperature": 0.2,
            "timeout": 120,
        }

    if provider == "ollama":  # local models
        return {
            "config_list": [
                {
                    "model": os.environ.get("OLLAMA_MODEL", "llama3.1"),
                    "base_url": "http://localhost:11434/v1",
                    "api_key": "ollama",  # placeholder
                }
            ],
            "temperature": 0.2,
            "timeout": 240,
        }

    raise ValueError(f"Unknown provider: {provider}")

"""Provider profiles for AgentWorldBench evaluation.

Every provider here speaks the OpenAI Chat Completions API; only the base URL, the API-key
environment variable and a few request-shape quirks differ. Add a provider by adding one
entry to PROVIDERS (or pass --provider custom --base-url ... for anything else).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key_env: Optional[str] = None      # env var that holds the key (None = no key needed)
    api_key_default: str = "EMPTY"         # used when the env var is unset / unsettable
    default_model: Optional[str] = None
    max_tokens_param: str = "max_tokens"
    supports_temperature: bool = True


PROVIDERS: Dict[str, Provider] = {
    # Original path: a local vLLM / SGLang server serving Qwen-AgentWorld.
    "vllm": Provider("vllm", "http://localhost:8000/v1", default_model="Qwen/Qwen-AgentWorld-35B-A3B"),
    "sglang": Provider("sglang", "http://localhost:8000/v1", default_model="Qwen/Qwen-AgentWorld-35B-A3B"),
    # Local Ollama (OpenAI-compatible endpoint since 0.1.24).
    "ollama": Provider("ollama", "http://localhost:11434/v1", api_key_env="OLLAMA_API_KEY",
                       api_key_default="ollama"),
    "deepseek": Provider("deepseek", "https://api.deepseek.com/v1", api_key_env="DEEPSEEK_API_KEY",
                         default_model="deepseek-chat"),
    "openrouter": Provider("openrouter", "https://openrouter.ai/api/v1", api_key_env="OPENROUTER_API_KEY"),
    "openai": Provider("openai", "https://api.openai.com/v1", api_key_env="OPENAI_API_KEY",
                       default_model="gpt-4.1"),
    "kimi": Provider("kimi", "https://api.moonshot.ai/v1", api_key_env="KIMI_API_KEY"),
    "minimax": Provider("minimax", "https://api.minimax.io/v1", api_key_env="MINIMAX_API_KEY"),
    "custom": Provider("custom", ""),
}

# Models that reject `max_tokens` / a non-default temperature on the OpenAI endpoint.
_OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _is_openai_reasoning(provider: str, model: str) -> bool:
    return provider == "openai" and (model or "").lower().startswith(_OPENAI_REASONING_PREFIXES)


class ProviderError(ValueError):
    """Raised when a provider/model/endpoint combination cannot be resolved."""


def resolve_endpoint(
    provider: Optional[str],
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> tuple[str, str, str, Provider]:
    """Return (base_url, api_key, model, provider_profile).

    Precedence: an explicit base_url/api_key/model argument wins; otherwise the provider
    profile supplies it; the key falls back to the provider's env var, then its default.
    """
    name = (provider or "").strip().lower()
    if base_url:
        # Legacy invocation: --model-base-url with or without --provider.
        prof = PROVIDERS.get(name, PROVIDERS["custom"])
    else:
        if not name:
            raise ProviderError(
                "pass --provider (one of: " + ", ".join(sorted(PROVIDERS)) + ") or --model-base-url"
            )
        if name not in PROVIDERS:
            raise ProviderError(f"unknown provider '{name}'; known: " + ", ".join(sorted(PROVIDERS)))
        prof = PROVIDERS[name]
        if not prof.base_url:
            raise ProviderError(f"provider '{name}' needs an explicit --model-base-url")
        base_url = prof.base_url

    if not model:
        model = prof.default_model
    if not model:
        raise ProviderError(f"no --model given and provider '{name or 'custom'}' has no default model")

    if not api_key:
        if prof.api_key_env:
            api_key = os.environ.get(prof.api_key_env, "").strip()
        elif prof.name == "custom":
            # legacy judge invocation: --judge-base-url with the key in OPENAI_API_KEY
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        api_key = api_key or prof.api_key_default

    return base_url, api_key, model, prof


def request_params(prof: Provider, model: str, max_tokens: int, temperature: Optional[float]) -> dict:
    """The provider/model-specific keyword arguments for chat.completions.create."""
    params: dict = {}
    if _is_openai_reasoning(prof.name, model):
        params["max_completion_tokens"] = max_tokens
        # reasoning models keep their own temperature; sending one is rejected
    else:
        params[prof.max_tokens_param] = max_tokens
        if prof.supports_temperature and temperature is not None:
            params["temperature"] = temperature
    return params

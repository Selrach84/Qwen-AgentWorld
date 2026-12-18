"""Provider profiles for AgentWorldBench evaluation.

Most providers speak the OpenAI Chat Completions API; only the base URL, the API-key
environment variable and a few request-shape quirks differ. Two paid-subscription backends
(`claude`, `codex`) run through their own CLIs instead of an HTTP endpoint, because the
subscription credentials live in those tools (`claude -p`, `codex exec`), not in a raw API key.

Add an HTTP provider by adding one entry to PROVIDERS (or pass --provider custom --base-url ...).

Key lookup order for an api_key_env: process env -> ~/.hermes/.env -> ~/.dsh/.credentials.yaml
refs (the provider's `dsh_ref` when set). The key is never printed.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

_HERMES_ENV = Path.home() / ".hermes" / ".env"
_DSH_CREDENTIALS = Path.home() / ".dsh" / ".credentials.yaml"


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str = ""                     # empty for CLI-backed providers
    api_key_env: Optional[str] = None      # env var that holds the key (None = no key needed)
    api_key_default: str = "EMPTY"         # used when no key is found anywhere
    default_model: Optional[str] = None
    max_tokens_param: str = "max_tokens"
    supports_temperature: bool = True
    kind: str = "http"                     # "http" | "claude-cli" | "codex-cli"
    dsh_ref: Optional[str] = None          # ref name in ~/.dsh/.credentials.yaml


PROVIDERS: Dict[str, Provider] = {
    # Original path: a local vLLM / SGLang server serving Qwen-AgentWorld.
    "vllm": Provider("vllm", "http://localhost:8000/v1", default_model="Qwen/Qwen-AgentWorld-35B-A3B"),
    "sglang": Provider("sglang", "http://localhost:8000/v1", default_model="Qwen/Qwen-AgentWorld-35B-A3B"),
    # Local Ollama (OpenAI-compatible endpoint since 0.1.24).
    "ollama": Provider("ollama", "http://localhost:11434/v1", api_key_env="OLLAMA_API_KEY",
                       api_key_default="ollama"),
    # Ollama Cloud: GLM 5.3 / DeepSeek v4 pro / Kimi / MiniMax ... on the paid Ollama plan.
    "ollama-cloud": Provider("ollama-cloud", "https://ollama.com/v1", api_key_env="OLLAMA_API_KEY",
                             default_model="glm-5.3"),
    "deepseek": Provider("deepseek", "https://api.deepseek.com/v1", api_key_env="DEEPSEEK_API_KEY",
                         default_model="deepseek-chat"),
    "openrouter": Provider("openrouter", "https://openrouter.ai/api/v1", api_key_env="OPENROUTER_API_KEY"),
    "openai": Provider("openai", "https://api.openai.com/v1", api_key_env="OPENAI_API_KEY",
                       default_model="gpt-4.1"),
    "kimi": Provider("kimi", "https://api.moonshot.ai/v1", api_key_env="KIMI_API_KEY"),
    "minimax": Provider("minimax", "https://api.minimax.io/v1", api_key_env="MINIMAX_API_KEY"),
    # Paid Claude subscription through the Claude Code CLI (`claude -p`), no API credits needed.
    "claude": Provider("claude", kind="claude-cli", api_key_env="CLAUDE_CODE_OAUTH_TOKEN",
                       dsh_ref="ANTHROPIC_API_KEY", default_model="claude-sonnet-4-6"),
    # Paid ChatGPT (Codex) subscription through the Codex CLI (`codex exec`).
    "codex": Provider("codex", kind="codex-cli", default_model="gpt-6-sol"),
    "custom": Provider("custom", ""),
}

# Models that reject `max_tokens` / a non-default temperature on the OpenAI endpoint.
_OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _is_openai_reasoning(provider: str, model: str) -> bool:
    return provider == "openai" and (model or "").lower().startswith(_OPENAI_REASONING_PREFIXES)


class ProviderError(ValueError):
    """Raised when a provider/model/endpoint combination cannot be resolved."""


def _dotenv_value(name: str) -> str:
    try:
        text = _HERMES_ENV.read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        m = re.match(r"^\s*(?:export\s+)?([A-Z0-9_]+)\s*=\s*(.*)$", line)
        if m and m.group(1) == name:
            return m.group(2).strip().strip('"').strip("'")
    return ""


def _dsh_ref_value(name: str) -> str:
    try:
        lines = _DSH_CREDENTIALS.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    in_refs = False
    for line in lines:
        if line.rstrip() == "refs:":
            in_refs = True
            continue
        if in_refs:
            if line and not line.startswith("  "):
                break
            m = re.match(r"^  ([A-Z0-9_]+):\s*(.*)$", line)
            if m and m.group(1) == name:
                return m.group(2).strip().strip('"').strip("'")
    return ""


def lookup_key(name: str, dsh_ref: Optional[str] = None) -> str:
    """Resolve a credential: process env, then ~/.hermes/.env, then ~/.dsh refs."""
    for candidate in (name, dsh_ref):
        if not candidate:
            continue
        value = os.environ.get(candidate, "").strip()
        if value:
            return value
    for candidate in (name, dsh_ref):
        if not candidate:
            continue
        value = _dotenv_value(candidate) or _dsh_ref_value(candidate)
        if value:
            return value
    return ""


def resolve_endpoint(
    provider: Optional[str],
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> tuple[str, str, str, Provider]:
    """Return (base_url, api_key, model, provider_profile).

    Precedence: an explicit base_url/api_key/model argument wins; otherwise the provider
    profile supplies it; the key falls back to the provider's env var (or CLI credential store),
    then its default.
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
        if prof.kind == "http" and not prof.base_url:
            raise ProviderError(f"provider '{name}' needs an explicit --model-base-url")
        base_url = base_url or prof.base_url

    if not model:
        model = prof.default_model
    if not model:
        raise ProviderError(f"no --model given and provider '{name or 'custom'}' has no default model")

    if not api_key:
        if prof.kind != "http":
            # CLI providers authenticate with their own credentials (CLI login or token env)
            api_key = lookup_key(prof.api_key_env, prof.dsh_ref) if prof.api_key_env else ""
        else:
            if prof.api_key_env:
                api_key = lookup_key(prof.api_key_env) or prof.api_key_default
            elif prof.name == "custom":
                # legacy judge invocation: --judge-base-url with the key in OPENAI_API_KEY
                api_key = lookup_key("OPENAI_API_KEY")
            api_key = api_key or prof.api_key_default

    if prof.kind == "claude-cli" and not api_key:
        raise ProviderError(
            "provider 'claude' needs a Claude subscription token: run `claude setup-token` and "
            "export CLAUDE_CODE_OAUTH_TOKEN (or login with `claude /login`)"
        )

    return base_url, api_key, model, prof


def request_params(prof: Provider, model: str, max_tokens: int, temperature: Optional[float]) -> dict:
    """The provider/model-specific keyword arguments for chat.completions.create."""
    if prof.kind != "http":
        return {}                          # CLI providers take no request kwargs
    params: dict = {}
    if _is_openai_reasoning(prof.name, model):
        params["max_completion_tokens"] = max_tokens
        # reasoning models keep their own temperature; sending one is rejected
    else:
        params[prof.max_tokens_param] = max_tokens
        if prof.supports_temperature and temperature is not None:
            params["temperature"] = temperature
    return params

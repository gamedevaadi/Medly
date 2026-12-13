"""Resolve the server-configured, resilient LLM routes."""

from __future__ import annotations

from fastapi import Request

from app.config import (
    DEFAULT_OPENAI_MODEL,
    ENV_OPENAI_API_KEY,
    FEATHERLESS_API_KEY,
    FEATHERLESS_BASE_URL,
    FEATHERLESS_MODEL,
    PRUNE_API_KEY,
    PRUNE_BASE_URL,
)
from app.database import Database, db as default_db
from app.providers.base import LLMProvider, ProviderError
from app.providers.openai_provider import OpenAIProvider
from app.providers.resilient import ResilientProvider


def _openrouter_provider(api_key: str, model: str) -> OpenAIProvider:
    return OpenAIProvider(api_key=api_key, model=model, provider_name="openai")


def _featherless_provider() -> OpenAIProvider | None:
    if not FEATHERLESS_API_KEY:
        return None
    return OpenAIProvider(
        api_key=FEATHERLESS_API_KEY,
        model=FEATHERLESS_MODEL,
        base_url=f"{FEATHERLESS_BASE_URL}/chat/completions",
        provider_name="openai",
        extra_headers={
            "HTTP-Referer": "https://medly-ai-theta.vercel.app",
            "X-Title": "Medly",
        },
    )


def get_provider_by_name(
    provider_name: str = "openai",
    api_key: str | None = None,
    model: str | None = None,
    database: Database = default_db,
) -> LLMProvider:
    """Build the configured provider chain; client keys never override gateway routing."""
    if provider_name.strip().lower() not in {"openai", "auto"}:
        raise ProviderError("MedGuide is configured to use OpenRouter Meta Llama.", status_code=400)
    settings = database.get_settings()
    key = ENV_OPENAI_API_KEY or api_key or settings.get("openai_api_key", "")
    model_name = DEFAULT_OPENAI_MODEL or model or settings.get("openai_model", "")
    openrouter = _openrouter_provider(key, model_name)
    featherless = _featherless_provider()
    # Prescription uploads need vision; the default Llama model may be text-only
    # or unavailable through the primary gateway. Use OpenRouter's dynamic router
    # as a vision-capable fallback in either configuration.
    vision_fallback = _openrouter_provider(key, "openrouter/free") if key else None

    if PRUNE_API_KEY:
        primary: LLMProvider = OpenAIProvider(
            api_key=PRUNE_API_KEY,
            model=model_name,
            base_url=f"{PRUNE_BASE_URL}/chat/completions",
            provider_name="openai",
            extra_headers={"X-Prune-Feature-Id": "medly"},
        )
        text_fallbacks = [provider for provider in (featherless, openrouter) if provider is not None]
        image_fallbacks = [vision_fallback] if vision_fallback is not None else []
    else:
        primary = openrouter
        text_fallbacks = [featherless] if featherless is not None else []
        image_fallbacks = [vision_fallback] if vision_fallback is not None else []

    return ResilientProvider(
        primary=primary,
        text_fallbacks=text_fallbacks,
        image_fallbacks=image_fallbacks,
        image_provider=vision_fallback,
        audio_provider=openrouter,
    )


def get_active_provider(database: Database = default_db) -> LLMProvider:
    """Return the server-configured resilient provider chain."""
    return get_provider_by_name("openai", database=database)


def get_provider_for_request(request: Request, database: Database = default_db) -> LLMProvider:
    """Use server-side gateways; clients cannot override credentials or model."""
    return get_active_provider(database)

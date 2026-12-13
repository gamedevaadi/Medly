"""Keep LLM features available when an upstream provider is unavailable."""

from __future__ import annotations

import logging
from typing import Any

from app.providers.base import LLMProvider, ProviderError, clean_mime_type

logger = logging.getLogger(__name__)


class ResilientProvider(LLMProvider):
    """Try the primary route first, then use configured compatible fallbacks.

    Policy blocks from the primary provider are never bypassed. Image requests
    skip the text-only fallback so prescription images are sent only to a
    configured vision-capable route.
    """

    name = "openai"

    def __init__(
        self,
        primary: LLMProvider,
        text_fallbacks: list[LLMProvider] | None = None,
        image_fallbacks: list[LLMProvider] | None = None,
        image_provider: LLMProvider | None = None,
        audio_provider: LLMProvider | None = None,
    ) -> None:
        self.primary = primary
        self.text_fallbacks = text_fallbacks or []
        self.image_fallbacks = image_fallbacks or []
        self.image_provider = image_provider
        self.audio_provider = audio_provider
        self.model = primary.model

    async def _call(self, method_name: str, fallbacks: list[LLMProvider], *args: Any, **kwargs: Any) -> str:
        saved_error: ProviderError | None = None
        try:
            return await getattr(self.primary, method_name)(*args, **kwargs)
        except ProviderError as primary_error:
            if primary_error.policy_block:
                raise
            saved_error = primary_error

        for fallback in fallbacks:
            logger.warning("Primary model request failed; trying configured fallback route.")
            try:
                result = await getattr(fallback, method_name)(*args, **kwargs)
                self.model = fallback.model
                return result
            except ProviderError:
                continue

        assert saved_error is not None
        raise saved_error

    async def generate_text(self, prompt: str, system_prompt: str = "", json_mode: bool = False) -> str:
        return await self._call(
            "generate_text",
            self.text_fallbacks,
            prompt,
            system_prompt=system_prompt,
            json_mode=json_mode,
        )

    async def analyze_document(
        self,
        file_bytes: bytes,
        mime_type: str,
        prompt: str,
        system_prompt: str = "",
        json_mode: bool = False,
    ) -> str:
        is_pdf = clean_mime_type(mime_type) == "application/pdf"
        if not is_pdf and self.image_provider is not None:
            return await self.image_provider.analyze_document(
                file_bytes,
                mime_type,
                prompt,
                system_prompt=system_prompt,
                json_mode=json_mode,
            )
        fallbacks = self.text_fallbacks if is_pdf else self.image_fallbacks
        return await self._call(
            "analyze_document",
            fallbacks,
            file_bytes,
            mime_type,
            prompt,
            system_prompt=system_prompt,
            json_mode=json_mode,
        )

    async def understand_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        prompt: str,
        system_prompt: str = "",
        json_mode: bool = False,
    ) -> str:
        # GNANI handles voice transcription when configured. If it is not,
        # preserve the current direct OpenRouter transcription path.
        provider = self.audio_provider or self.primary
        return await provider.understand_audio(
            audio_bytes,
            mime_type,
            prompt,
            system_prompt=system_prompt,
            json_mode=json_mode,
        )

    async def test_connection(self) -> tuple[bool, str]:
        try:
            reply = await self.generate_text("Reply with OK in two words or less.")
            return True, f"Connected to {self.model}: {reply}"
        except ProviderError as exc:
            return False, exc.message

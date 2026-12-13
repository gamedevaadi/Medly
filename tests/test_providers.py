"""Unit tests for AI provider abstraction, mime cleanup, and JSON extraction."""

from __future__ import annotations

import asyncio
from io import BytesIO

import pytest
from PIL import Image

from app.database import Database
from app.providers.base import ProviderError, clean_mime_type, extract_json_object
from app.providers.factory import get_active_provider
from app.providers.gemini_provider import GeminiProvider
from app.providers.openai_provider import OpenAIProvider
from app.providers.resilient import ResilientProvider
from app.services.prescription_service import parse_prescription_document


def test_clean_mime_type():
    assert clean_mime_type("audio/webm;codecs=opus") == "audio/webm"
    assert clean_mime_type("IMAGE/PNG") == "image/png"
    assert clean_mime_type("", default="audio/ogg") == "audio/ogg"


def test_extract_json_object_with_code_fences():
    raw = '```json\n{"detected_language": "hi-IN", "reply_text": "नमस्ते"}\n```'
    parsed = extract_json_object(raw)
    assert parsed["detected_language"] == "hi-IN"
    assert parsed["reply_text"] == "नमस्ते"


def test_provider_factory_uses_server_configured_resilient_route(tmp_path):
    db = Database(tmp_path / "prov.db")
    db.init_db()

    p1 = get_active_provider(database=db)
    assert isinstance(p1, ResilientProvider)

    db.update_settings({"ai_provider": "openai", "openai_api_key": "sk-abc"})
    p2 = get_active_provider(database=db)
    assert isinstance(p2, ResilientProvider)
    assert p2.primary.api_key != "sk-abc"


def test_missing_api_key_raises_provider_error():
    g = GeminiProvider(api_key="")
    with pytest.raises(ProviderError) as exc:
        asyncio.run(g.generate_text("hello"))
    assert "Gemini API key is not configured" in exc.value.message


def test_missing_openrouter_key_explains_server_configuration():
    provider = OpenAIProvider(api_key="")
    with pytest.raises(ProviderError) as exc:
        asyncio.run(provider.generate_text("hello"))
    assert "OpenRouter API key is not configured" in exc.value.message
    assert "OPENROUTER_API_KEY" in exc.value.message
    assert "server .env" in exc.value.message


def test_large_prescription_image_is_shrunk_before_ai_analysis():
    source = BytesIO()
    Image.effect_noise((2000, 1400), 100).convert("RGB").save(source, format="PNG")
    original = source.getvalue()

    class RecordingProvider:
        async def analyze_document(self, file_bytes, mime_type, prompt, system_prompt="", json_mode=False):
            self.sent_bytes = file_bytes
            self.sent_mime_type = mime_type
            return '{"medications": []}'

    provider = RecordingProvider()
    result = asyncio.run(parse_prescription_document(provider, original, "image/png"))

    assert result["medications"] == []
    assert provider.sent_mime_type == "image/jpeg"
    assert len(provider.sent_bytes) <= 700_000

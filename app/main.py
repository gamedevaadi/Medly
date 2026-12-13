"""FastAPI entry point for MedGuide AI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from app.auth import require_user
from app.config import IS_VERCEL
from app.dependencies import get_user_database
from app.providers.base import ProviderError
from app.routers import chat, cyberwave, places, prescriptions, records, settings

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


app = FastAPI(
    title="MedGuide AI",
    description="Multilingual voice medical schedule, symptom records advisor, and nearby care finder.",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.exception_handler(ProviderError)
async def provider_error_handler(_request: Request, exc: ProviderError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


app.include_router(settings.router)
app.include_router(cyberwave.router)
app.include_router(prescriptions.router)
app.include_router(records.router)
app.include_router(places.router)
app.include_router(chat.router)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def add_frame_protection_header(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Permissions-Policy"] = "geolocation=(self), microphone=(self), camera=()"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "base-uri 'self'; object-src 'none'; frame-ancestors 'none'; form-action 'self'; "
        "script-src 'self' https://unpkg.com https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://unpkg.com; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "img-src 'self' data: blob: https:; "
        "media-src 'self' https://cdn.pixabay.com blob:; "
        "connect-src 'self' https://*.supabase.co wss://*.supabase.co"
    )
    return response


@app.middleware("http")
async def require_authenticated_api(request: Request, call_next):
    if request.url.path.startswith("/api/") and request.url.path not in {"/api/config", "/api/health"}:
        try:
            request.state.user = await require_user(request)
        except Exception as exc:
            from fastapi import HTTPException
            from fastapi.responses import JSONResponse

            if isinstance(exc, HTTPException):
                return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
            raise
    return await call_next(request)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "assets" / "favicon.ico"), media_type="image/x-icon")


@app.get("/robots.txt", response_class=PlainTextResponse, include_in_schema=False)
def serve_robots_txt() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "robots.txt"), media_type="text/plain")


@app.get("/sitemap.xml", include_in_schema=False)
def serve_sitemap() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "sitemap.xml"), media_type="application/xml")


@app.get("/api/config")
def public_config() -> dict[str, str]:
    from app.config import SUPABASE_PUBLISHABLE_KEY, SUPABASE_URL

    return {"supabase_url": SUPABASE_URL, "supabase_publishable_key": SUPABASE_PUBLISHABLE_KEY}


@app.get("/api/health")
def health_check() -> dict:
    return {"status": "ok", "ephemeral_storage": IS_VERCEL}

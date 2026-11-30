from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.account_routes import router as account_router
from app.api.case_routes import evaluation_router, router as case_router
from app.api.routes import router
from app.core import db
from app.core.config import settings
from app.detectors.registry import get_registry
from app.services import cases, risk

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")


CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
       "font-src https://fonts.gstatic.com; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
       "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


def _foreign_origin(request) -> bool:
    """A browser request sent by another website (cross-site request forgery)."""
    origin = request.headers.get("origin")
    if request.method in ("GET", "HEAD", "OPTIONS") or not origin or origin in settings.cors_origins:
        return False
    return urlsplit(origin).netloc != request.headers.get("host")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init()
    risk.load_rules()  # refuse to start with invalid rules
    get_registry()  # load models once at startup
    stop = threading.Event()
    purger = cases.start_purger(stop)
    yield
    stop.set()
    purger.join(timeout=10)


def create_app() -> FastAPI:
    app = FastAPI(
        title=f"{settings.app_name} API",
        version=settings.version,
        description="Passport & image forgery forensics console.",
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def harden(request, call_next):
        # Make the browser revalidate the page and its JS/CSS, so an old app.js is never kept
        if _foreign_origin(request):
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path not in ("/docs", "/redoc"):     # those pages load their UI from a CDN
            response.headers["Content-Security-Policy"] = CSP
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.include_router(account_router)
    app.include_router(case_router)
    app.include_router(evaluation_router)
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(settings.static_dir / "index.html")

    return app


app = create_app()

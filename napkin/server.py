"""The web app: static studio plus two API routes."""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from collections.abc import Callable

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import selfcheck
from .generator import (
    DEFAULT_MODEL,
    WEB,
    BadImage,
    GeminiGenerator,
    GenerationError,
    Generator,
    prepare_image,
)

MAX_UPLOAD = 10 * 1024 * 1024


class Refinement(BaseModel):
    html: str = Field(min_length=1, max_length=200_000)
    instruction: str = Field(min_length=1, max_length=1_000)


class RateLimit:
    """A sliding one-minute window, so a runaway loop can't drain the API quota."""

    def __init__(self, per_minute: int):
        self.per_minute, self.calls = per_minute, deque()

    def __call__(self) -> None:
        now = time.monotonic()
        while self.calls and now - self.calls[0] > 60:
            self.calls.popleft()
        if len(self.calls) >= self.per_minute:
            raise HTTPException(429, "Too many requests. Wait a minute and retry.")
        self.calls.append(now)


def create_app(
    make_generator: Callable[[], Generator] = GeminiGenerator, per_minute: int = 10
) -> FastAPI:
    app = FastAPI(title="Napkin-to-Code", version="2.0.0")
    # Refuse other Host names, which blocks DNS-rebinding access to a local server.
    hosts = os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1,testserver").split(",")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)
    limit = RateLimit(per_minute)

    def from_studio(x_napkin: str | None = Header(default=None)) -> None:
        # A custom header forces a CORS preflight, so other websites can't spend the key.
        if x_napkin != "studio":
            raise HTTPException(403, "Requests must come from the Napkin-to-Code page.")
        limit()

    @app.exception_handler(GenerationError)
    def generation_failed(_request, error: GenerationError):
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "keyConfigured": bool(os.getenv("GOOGLE_API_KEY")),
            "model": os.getenv("GEMINI_MODEL") or DEFAULT_MODEL,
            "selfCheck": selfcheck.available(),
        }

    @app.post("/api/generate", dependencies=[Depends(from_studio)])
    def generate(file: UploadFile, check: bool = False):
        raw = file.file.read(MAX_UPLOAD + 1)
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, "Images must be 10 MB or smaller.")
        try:
            jpeg = prepare_image(raw)
        except BadImage as error:
            raise HTTPException(415, str(error)) from error
        generator = make_generator()
        html = generator.generate(jpeg)
        if not check or not selfcheck.available():
            return {"html": html}
        try:
            fixed, changed = selfcheck.self_correct(generator, jpeg, html)
        except Exception:  # the check is a bonus; never lose the page that was already built
            logging.getLogger(__name__).exception("self-check failed")
            return {"html": html, "checked": False}
        return {"html": fixed, "checked": True, "changed": changed > 0}

    @app.post("/api/refine", dependencies=[Depends(from_studio)])
    def refine(request: Refinement):
        return {"html": make_generator().refine(request.html, request.instruction)}

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


load_dotenv()
app = create_app()

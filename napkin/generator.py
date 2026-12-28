"""Gemini calls and the cleanup of what comes back."""

from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageOps, UnidentifiedImageError

WEB = Path(__file__).resolve().parents[1] / "web"
PROMPTS = json.loads((WEB / "prompts.json").read_text())
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_SIDE = 1600
REQUEST_TIMEOUT_MS = 180_000


class BadImage(ValueError):
    """The upload is not an image we can use."""


class GenerationError(RuntimeError):
    """The model call failed. `status` is the HTTP status to report."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


class Generator(Protocol):
    model: str

    def generate(self, jpeg: bytes) -> str: ...

    def refine(self, html: str, instruction: str) -> str: ...


def prepare_image(raw: bytes) -> bytes:
    """Validate, rotate upright, shrink and re-encode. Re-encoding drops EXIF data such as GPS."""
    try:
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image)
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise BadImage("That file isn't a readable JPG, PNG or WebP image.") from error
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        paper = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(paper, image)
    image = image.convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=90)
    return out.getvalue()


def extract_html(text: str | None) -> str:
    """Pull the HTML document out of a model reply."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:html)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start = re.search(r"<!doctype html|<html|<body|<div|<main|<section|<form", text, re.IGNORECASE)
    if not start:
        raise GenerationError("The model didn't return a web page. Try a clearer sketch.")
    return text[start.start() :].strip()


class GeminiGenerator:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        from google import genai

        key = api_key or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise GenerationError("No GOOGLE_API_KEY is set. Add it to .env.", status=503)
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        from google.genai import types

        # Without a limit a stalled request hangs the page or the benchmark indefinitely.
        options = types.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
        self._client = genai.Client(api_key=key, http_options=options)

    def ask(self, contents: list) -> str:
        from google.genai import errors

        try:
            reply = self._client.models.generate_content(model=self.model, contents=contents)
        except errors.APIError as error:
            if error.code == 429:
                raise GenerationError(
                    "Gemini's rate limit was reached. Wait a minute and retry.", status=429
                ) from error
            raise GenerationError(f"Gemini returned an error ({error.code}).") from error
        except Exception as error:  # network failures surface as library-specific types
            raise GenerationError("Couldn't reach Gemini. Check your connection.") from error
        return reply.text

    def generate(self, jpeg: bytes) -> str:
        from google.genai import types

        image = types.Part.from_bytes(data=jpeg, mime_type="image/jpeg")
        return extract_html(self.ask([image, PROMPTS["generate"]]))

    def compare(self, sketch: bytes, render: bytes, html: str) -> str:
        """One self-check turn: the sketch, a screenshot of the page and its source."""
        from google.genai import types

        images = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in (sketch, render)]
        return self.ask([*images, f"{PROMPTS['check']}\n\n{html}"])

    def refine(self, html: str, instruction: str) -> str:
        prompt = f"{PROMPTS['refine']}\n\nRequested change: {instruction}\n\n{html}"
        return extract_html(self.ask([prompt]))

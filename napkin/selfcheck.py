"""Self-correction: render the generated page, show the model both pictures, apply its fixes.

The page is model output, so it is rendered with the network closed to everything except the
styling and placeholder hosts the generator is told to use.
"""

from __future__ import annotations

import importlib.util
import io
from collections.abc import Callable
from urllib.parse import urlsplit

from PIL import Image

from .generator import extract_html

ALLOWED_HOSTS = {"cdn.tailwindcss.com", "placehold.co", "fonts.googleapis.com", "fonts.gstatic.com"}
UNCHANGED = "NO CHANGES"
WIDTH, PHONE_WIDTH = 1200, 420


def available() -> bool:
    return importlib.util.find_spec("playwright") is not None


def _guard(route) -> None:
    url = urlsplit(route.request.url)
    if url.scheme == "data" or (url.scheme == "https" and url.hostname in ALLOWED_HOSTS):
        route.continue_()
    else:
        route.abort()


def screenshot(html: str, portrait: bool = False) -> bytes:
    """A full-page JPEG of `html` at a desktop width, or a phone width for a tall sketch."""
    from playwright.sync_api import sync_playwright

    width = PHONE_WIDTH if portrait else WIDTH
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": width, "height": 900})
            page.route("**/*", _guard)
            page.set_content(html, wait_until="networkidle", timeout=20_000)
            page.wait_for_timeout(400)  # let the Tailwind CDN finish styling
            clip = {"x": 0, "y": 0, "width": width, "height": 2400}
            return page.screenshot(type="jpeg", quality=85, full_page=True, clip=clip)
        finally:
            browser.close()


def self_correct(
    generator,
    sketch: bytes,
    html: str,
    rounds: int = 1,
    render: Callable[[str, bool], bytes] = screenshot,
) -> tuple[str, int]:
    """Return the checked page and how many rounds actually changed it.

    Each round is one model call. It stops early when the model reports no differences or
    replies with something that is not a page, so a bad reply never loses the first result.
    """
    portrait = _is_portrait(sketch)
    changed = 0
    for _ in range(rounds):
        reply = generator.compare(sketch, render(html, portrait), html)
        if reply is None or UNCHANGED in reply[:200].upper():
            break
        try:
            fixed = extract_html(reply)
        except RuntimeError:  # GenerationError: no page in the reply
            break
        if "</html>" not in fixed.lower():  # a cut-off reply is worse than what we have
            break
        html, changed = fixed, changed + 1
    return html, changed


def _is_portrait(jpeg: bytes) -> bool:
    with Image.open(io.BytesIO(jpeg)) as image:
        return image.height > image.width * 1.2

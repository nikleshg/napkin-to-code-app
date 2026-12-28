import io

import pytest
from PIL import Image

from napkin.generator import BadImage, GeminiGenerator, GenerationError, extract_html, prepare_image

PAGE = "<!DOCTYPE html><html><body>hi</body></html>"


@pytest.mark.parametrize(
    "reply",
    [PAGE, f"```html\n{PAGE}\n```", f"Here you go:\n```\n{PAGE}\n```\nEnjoy!", f"Sure!\n{PAGE}"],
)
def test_extract_html_strips_chatter(reply):
    assert extract_html(reply) == PAGE


@pytest.mark.parametrize("reply", ["", None, "I can't help with that."])
def test_extract_html_rejects_non_pages(reply):
    with pytest.raises(GenerationError):
        extract_html(reply)


def test_transparency_becomes_white_paper(png):
    image = Image.open(io.BytesIO(prepare_image(png)))
    assert image.format == "JPEG"
    assert image.getpixel((10, 10)) == (255, 255, 255)


def test_large_photos_are_shrunk_and_lose_metadata():
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"
    out = io.BytesIO()
    Image.new("RGB", (4000, 3000)).save(out, "JPEG", exif=exif)
    image = Image.open(io.BytesIO(prepare_image(out.getvalue())))
    assert max(image.size) == 1600
    assert not image.getexif()


def test_garbage_is_not_an_image():
    with pytest.raises(BadImage):
        prepare_image(b"not an image")


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(GenerationError) as caught:
        GeminiGenerator()
    assert caught.value.status == 503

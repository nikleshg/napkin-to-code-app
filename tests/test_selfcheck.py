"""The self-correction loop with a stand-in model and no browser."""

import io

from PIL import Image

from napkin.selfcheck import self_correct

PAGE = "<!DOCTYPE html><html><body>first</body></html>"
BETTER = "<!DOCTYPE html><html><body>fixed</body></html>"


def sketch(size=(400, 300)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, "JPEG")
    return out.getvalue()


class Model:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def compare(self, sketch, render, html):
        self.seen.append(html)
        return self.replies.pop(0)


def run(model, rounds=1, size=(400, 300)):
    return self_correct(model, sketch(size), PAGE, rounds, render=lambda html, portrait: b"shot")


def test_applies_a_correction_then_stops_when_satisfied():
    model = Model(BETTER, "NO CHANGES")
    assert run(model, rounds=3) == (BETTER, 1)
    assert model.seen == [PAGE, BETTER]


def test_keeps_the_first_page_when_the_reply_is_unusable():
    for reply in ("I think it looks great!", "<!DOCTYPE html><html><body>cut off", "", None):
        assert run(Model(reply)) == (PAGE, 0)


def test_tall_sketches_are_rendered_at_phone_width():
    seen = []
    self_correct(
        Model("NO CHANGES"),
        sketch((300, 600)),
        PAGE,
        render=lambda html, portrait: seen.append(portrait) or b"",
    )
    assert seen == [True]

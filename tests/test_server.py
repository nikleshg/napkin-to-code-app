import pytest
from fastapi.testclient import TestClient

from napkin import server
from napkin.generator import GenerationError

PAGE = "<!DOCTYPE html><html><body>built</body></html>"
STUDIO = {"X-Napkin": "studio"}


class Fake:
    model = "fake"

    def generate(self, jpeg):
        assert jpeg[:2] == b"\xff\xd8"
        return PAGE

    def refine(self, html, instruction):
        return html.replace("built", instruction)


class Failing(Fake):
    def generate(self, jpeg):
        raise GenerationError("Gemini's rate limit was reached.", status=429)


def client(generator=Fake, **kwargs):
    return TestClient(server.create_app(generator, **kwargs))


def upload(api, data, headers=STUDIO):
    return api.post("/api/generate", files={"file": ("s.png", data, "image/png")}, headers=headers)


def test_generate_then_refine(png):
    api = client()
    built = upload(api, png)
    assert built.json() == {"html": PAGE}
    changed = api.post("/api/refine", json={"html": PAGE, "instruction": "green"}, headers=STUDIO)
    assert "green" in changed.json()["html"]


def test_other_websites_cannot_spend_the_key(png):
    assert upload(client(), png, headers={}).status_code == 403


def test_unknown_host_is_refused():
    assert client().get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_bad_and_oversized_uploads(png, monkeypatch):
    assert upload(client(), b"nope").status_code == 415
    monkeypatch.setattr(server, "MAX_UPLOAD", 10)
    assert upload(client(), png).status_code == 413


def test_rate_limit(png):
    api = client(per_minute=2)
    assert [upload(api, png).status_code for _ in range(3)] == [200, 200, 429]


def test_model_errors_keep_their_status(png):
    response = upload(client(Failing), png)
    assert response.status_code == 429
    assert response.json()["detail"] == "Gemini's rate limit was reached."


def test_refine_limits_input():
    body = {"html": PAGE, "instruction": "x" * 1001}
    assert client().post("/api/refine", json=body, headers=STUDIO).status_code == 422


@pytest.mark.parametrize("path", ["/", "/app.js", "/prompts.json", "/api/health"])
def test_studio_is_served(path):
    assert client().get(path).status_code == 200

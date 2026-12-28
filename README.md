# Napkin-to-Code

Draw a wireframe, or photograph one, and get a working HTML page back. Then ask for changes in plain English.

![Drawing a wireframe, building the page and restyling it](docs/demo.gif)

**Live demo:** https://nikleshg.github.io/napkin-to-code-app/ · the examples work without a key; to build your own, paste a free [Gemini API key](https://aistudio.google.com/apikey).

## What it does

- Draw on the built-in sketchpad, or upload, paste or photograph a sketch.
- Preview the page at phone, tablet or desktop width, read the code, copy or download it.
- Describe a change ("make it dark with a green button") and step back through versions.

![The studio: sketch on the left, generated page on the right](docs/studio.png)

## Measured

16 wireframes with known contents, one generation each on `gemini-3.5-flash-lite` (December 2026). Each page is rendered in headless Chromium and checked automatically: is every label there, do buttons, fields and images exist as real elements, and is everything still in the same order?

| Prompt | Checks passed | Text | Working controls | Layout order | Pages with no misses |
|---|---|---|---|---|---|
| First version's one-line prompt | 294 / 300 (98.0%) | 91 / 91 | 44 / 50 | 159 / 159 | 13 / 16 |
| Current prompt | 300 / 300 (100%) | 91 / 91 | 50 / 50 | 159 / 159 | 16 / 16 |

The difference is that the one-line prompt sometimes drew a text field as plain text, so you couldn't type in it.

**Read this narrowly.** The sketches are drawn by a script in a handwriting font, clean and well spaced, and there is one run per sketch. A perfect score means the benchmark is now too easy to separate better prompts or models, not that the tool is always right. It doesn't measure visual design, and messy photos of real handwriting will do worse.

## Run it

Python 3.10+ and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your key
python -m napkin            # http://127.0.0.1:8000
```

Or convert one file: `python -m napkin examples/login.jpg -o page.html`.

## How it works

```
sketch ─▶ browser ─▶ FastAPI (validate, rotate, shrink, strip metadata) ─▶ Gemini
                                                                             │
          sandboxed preview ◀── extract the HTML document ◀──────────────────┘
```

- `napkin/`: the server, image handling and Gemini client.
- `web/`: the studio, in plain HTML, CSS and JavaScript with no build step. Both modes read the same `web/prompts.json`.
- `eval/`: benchmark sketches, saved model outputs and the scorer. `python -m eval.score` reproduces the table without any API calls.

### Safety choices

- Generated pages are untrusted: the preview is a sandboxed iframe with no access to the app, plus a content policy that blocks it from sending data out.
- The server only accepts requests from its own page, refuses unknown host names, limits uploads to 10 MB and rate-limits generation, so another website can't spend your key.
- Photo metadata, including GPS location, is removed before the image is sent.
- The hosted demo has no server: your key stays in that browser tab and goes only to Google.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # no API calls
```

# Napkin-to-Code

Draw a wireframe, or photograph one, and get a working HTML page back. Then ask for changes in plain English.

![Drawing a wireframe, building the page and restyling it](docs/demo.gif)

**Live demo:** https://nikleshg.github.io/napkin-to-code-app/ · draw and build with no key using the built-in detector, or paste a free [Gemini API key](https://aistudio.google.com/apikey) to have your handwriting read.

## What it does

- Draw on the built-in sketchpad, or upload, paste or photograph a sketch.
- Build it two ways: **free**, with a small detector trained for this project that runs in your browser, or with **Gemini**, which also reads your words.
- Preview the page at phone, tablet or desktop width, read the code, copy or download it.
- Describe a change ("make it dark with a green button") and step back through versions.

![The studio: sketch on the left, generated page on the right](docs/studio.png)

## The free detector

![Drawing a wireframe and building it with the free detector, then a photographed sketch](docs/detector.gif)

A 3.3 MB model (MobileNetV3 with a CenterNet-style head) finds boxes, buttons, fields, images and lines of writing. Plain code then nests what sits inside a card and cuts the rest into rows and columns. It builds a page in under a second, and nothing leaves the browser.

**It does not read handwriting.** Every label comes out as a placeholder ("Heading", "Text", "Button"). Reading it would need a separate text-recognition model. It also has no class for checkboxes, switches or sliders.

It was trained only on synthetic sketches drawn by [`detector/synth.py`](detector/synth.py), and measured on 199 photos of real hand-drawn app screens from [Sketch2aia](https://gqs.ufsc.br/sketch2aia-mobile-user-interface-sketches/) that it never trained on:

| Real test sketches | Elements | AP at IoU 0.5 | Precision | Recall |
|---|---|---|---|---|
| Image | 124 | 0.93 | 74% | 94% |
| Field | 111 | 0.67 | 65% | 67% |
| Button | 517 | 0.66 | 89% | 55% |
| Writing | 475 | 0.46 | 62% | 48% |
| **All** | 1,227 | **0.68** | 73% | 57% |

On synthetic pages it scores 0.95, so **most of the remaining error is the gap between my drawing code and real hands**: it misses about four real elements in ten. The exact numbers are in [`detector/report.json`](detector/report.json).

A second set of 80 real photos was used to choose the checkpoint and threshold, and to decide what the synthetic pages were missing (stacked lines of writing, large pictures, faint pencil). Fixing those took the score on those 80 from 0.47 to 0.57. The 199 test photos were read once, at the end.

## Measured

### Clean sketches

16 wireframes with known contents, one generation each on `gemini-3.5-flash-lite` (December 2026). Each page is rendered in headless Chromium and checked automatically: is every label there, do buttons, fields and images exist as real elements, and is everything still in the same order?

| Prompt | Checks passed | Text | Working controls | Layout order | Pages with no misses |
|---|---|---|---|---|---|
| First version's one-line prompt | 294 / 300 (98.0%) | 91 / 91 | 44 / 50 | 159 / 159 | 13 / 16 |
| Current prompt | 300 / 300 (100%) | 91 / 91 | 50 / 50 | 159 / 159 | 16 / 16 |

The difference is that the one-line prompt sometimes drew a text field as plain text, so you couldn't type in it.

**Read this narrowly.** The clean sketches are drawn by a script in a handwriting font, clean and well spaced, and there is one run per sketch. A perfect score means the benchmark is now too easy to separate better prompts or models, not that the tool is always right. It doesn't measure visual design, and messy photos of real handwriting will do worse.

### Compared across tools

The same sketches through our detector, Gemini, and an open vision model running locally ([Qwen3-VL 8B](https://ollama.com/library/qwen3-vl) in Ollama, the non-thinking build, same prompt as Gemini), one run each:

| 16 clean sketches | Words read | Right elements | Same place | Median time |
|---|---|---|---|---|
| Our detector, 3.3 MB in the browser | none | 0.95 | 0.82 | 0.1 s |
| Gemini 3.5 Flash-Lite | 91 / 91 | 0.99 | 0.82 | 3.2 s |
| Qwen3-VL 8B, 6 GB on a laptop | 91 / 91 | 0.98 | 0.71 | 24 s |

| 16 harder sketches | Words read | Right elements | Same place | All word-based checks | Median time |
|---|---|---|---|---|---|
| Our detector | none | 0.86 | 0.81 | not applicable | 0.1 s |
| Qwen3-VL 8B | 201 / 201 | 0.93 | 0.66 | 930 / 958 (97.1%) | 39 s |
| Gemini | not run yet | | | | |

- **Right elements** is an F1 score for having the right number of each kind of element, wherever it is.
- **Same place** also requires each to sit where it did in the sketch. It favours the detector, which copies positions literally, while a model may re-space a page and still be faithful. Read it as "how literal is the layout", not "how good is the page".
- Words are what separate them. The detector's case is that it is instant, free and private, not that it is as good.

The harder set is 16 denser wireframes in unfamiliar handwriting, with checkboxes and crossed-out words, "photographed" with tilt, shadow and blur ([`eval/hard/`](eval/hard/)). Perfect detections fed through the page builder score 0.94 on it; the gap is mostly checkboxes. Both sets are drawn by scripts I wrote, so the real-photo test above says more about the detector than these do.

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
- `web/detector/`: the free mode: the model, its browser inference and the page builder.
- `detector/`: the synthetic sketch generator, training and evaluation.
- `eval/`: benchmark sketches, saved model outputs and the scorer. `python -m eval.score` and `python -m eval.score hard` reproduce the tables without any API calls.

### Safety choices

- Generated pages are untrusted: the preview is a sandboxed iframe with no access to the app, plus a content policy that blocks it from sending data out.
- The server only accepts requests from its own page, refuses unknown host names, limits uploads to 10 MB and rate-limits generation, so another website can't spend your key.
- Photo metadata, including GPS location, is removed before the image is sent.
- The hosted demo has no server: your key stays in that browser tab and goes only to Google.

## Train the detector

```bash
pip install -r requirements-train.txt
sh detector/fonts.sh                              # handwriting fonts, SIL OFL
python -m detector.sketch2aia                     # real test sketches, about 170 MB
python -m detector.train --epochs 24              # synthetic pages drawn on the fly
python -m detector.train --init runs/detector/model.pth --first-seed 200000 \
  --epochs 12 --lr 5e-4 --out runs/detector2
python -m detector.export runs/detector2/model.pth
```

About 90 minutes on an Apple M3 Pro. The shipped model's first stage was stopped at epoch 16, after its real-sketch score had levelled off, and the synthetic pages were improved before the fine-tune, so a rerun will not match it exactly. Sketch2aia is by Baulé, Gresse von Wangenheim and von Wangenheim (UFSC), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); it is used only for evaluation and is not included here.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # no API calls
```

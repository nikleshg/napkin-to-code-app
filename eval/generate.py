"""Generate one page per sketch with a chosen engine, saving each reply. Existing files are
never redone, so nothing is paid for twice.

python -m eval.generate studio                        # Gemini, the prompt the app ships with
python -m eval.generate original                      # the first version's one-line prompt
python -m eval.generate studio --suite hard --model gemini-3.8-flash
python -m eval.generate check --suite hard            # one self-check of each "studio" page
python -m eval.generate ollama --suite hard --model qwen3-vl:8b      # local, free
python -m eval.generate detector --suite hard         # our detector in a real browser, free

Add --dry-run to see how many calls a command would make.
"""

from __future__ import annotations

import argparse
import base64
import functools
import http.server
import json
import threading
import time
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

from napkin.generator import (
    DEFAULT_MODEL,
    PROMPTS,
    WEB,
    GeminiGenerator,
    extract_html,
    prepare_image,
)
from napkin.selfcheck import self_correct

from .score import SUITES

HERE = Path(__file__).parent
SKETCHES = {"easy": ("sketches", "png"), "hard": ("hard", "jpg")}
ORIGINAL_PROMPT = "Convert this wireframe to HTML/Tailwind CSS. Return ONLY code."
OLLAMA = "http://127.0.0.1:11434/api/chat"


def folder_name(variant: str, model: str) -> str:
    if variant == "detector":
        return "detector"
    if variant == "ollama":
        return model.replace(":", "-").replace("/", "-")
    return variant if model == DEFAULT_MODEL else f"{variant}-{model}"


def ollama(model: str, jpeg: bytes) -> str:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 8192},
        "messages": [
            {
                "role": "user",
                "content": PROMPTS["generate"],
                "images": [base64.b64encode(jpeg).decode()],
            }
        ],
    }
    request = urllib.request.Request(
        OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return extract_html(json.load(response)["message"]["content"])


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def detector_pages(sketches: dict[str, Path], save) -> None:
    """Run the shipped browser code itself, so the score is for what visitors get."""
    from playwright.sync_api import sync_playwright

    handler = functools.partial(Quiet, directory=str(WEB))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            run = """async ([url, mime]) => {
              const detector = await import("./detector/detect.js");
              const blob = await (await fetch(`data:${mime};base64,${url}`)).blob();
              return detector.generate(blob);
            }"""
            for name, path in sketches.items():
                data = base64.b64encode(prepare_image(path.read_bytes())).decode()
                started = time.time()
                try:
                    save(name, page.evaluate(run, [data, "image/jpeg"]), time.time() - started)
                except Exception as error:
                    print(f"{name}: {error}", flush=True)
            browser.close()
    finally:
        server.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", choices=["original", "studio", "check", "ollama", "detector"])
    ap.add_argument("--suite", choices=list(SUITES), default="easy")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    load_dotenv()

    specs, outputs, _ = SUITES[args.suite]
    source, extension = SKETCHES[args.suite]
    out = HERE / outputs / folder_name(args.variant, args.model)
    drafts = HERE / outputs / folder_name("studio", args.model)
    names = [n for n in (args.only or specs) if not (out / f"{n}.html").exists()]
    if args.variant == "check":
        missing = [n for n in names if not (drafts / f"{n}.html").exists()]
        if missing and not args.dry_run:
            raise SystemExit(f"Generate the studio drafts first; missing: {', '.join(missing)}")
    print(f"{len(names)} pages to generate in {out.relative_to(HERE.parent)}", flush=True)
    if args.dry_run or not names:
        return
    out.mkdir(parents=True, exist_ok=True)
    log = out / "calls.json"
    calls = json.loads(log.read_text()) if log.exists() else {}
    label = "our detector" if args.variant == "detector" else args.model

    def save(name: str, html: str, seconds: float, **extra) -> None:
        (out / f"{name}.html").write_text(html)
        calls[name] = {"seconds": round(seconds, 1), "model": label, **extra}
        log.write_text(json.dumps(calls, indent=2))
        print(f"{name}: {seconds:.1f}s {extra or ''}", flush=True)

    paths = {n: HERE / source / f"{n}.{extension}" for n in names}
    if args.variant == "detector":
        detector_pages(paths, save)
        return
    generator = None if args.variant == "ollama" else GeminiGenerator(model=args.model)
    for name, path in paths.items():
        jpeg = prepare_image(path.read_bytes())
        started, extra = time.time(), {}
        try:
            if args.variant == "ollama":
                html = ollama(args.model, jpeg)
            elif args.variant == "check":
                draft = (drafts / f"{name}.html").read_text()
                html, changed = self_correct(generator, jpeg, draft)
                extra = {"changed": bool(changed)}
            else:
                from google.genai import types

                image = types.Part.from_bytes(data=jpeg, mime_type="image/jpeg")
                prompt = ORIGINAL_PROMPT if args.variant == "original" else PROMPTS["generate"]
                html = extract_html(generator.ask([image, prompt]))
        except Exception as error:  # keep going; a missing page is visible in the results
            print(f"{name}: {error}", flush=True)
            continue
        save(name, html, time.time() - started, **extra)


if __name__ == "__main__":
    main()

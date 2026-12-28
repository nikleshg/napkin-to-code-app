"""Call Gemini once per sketch and variant, saving each reply. Existing files are never redone.

python -m eval.generate studio                       # the prompt the app ships with
python -m eval.generate original                     # the first version's one-line prompt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from napkin.generator import (
    DEFAULT_MODEL,
    PROMPTS,
    GeminiGenerator,
    extract_html,
    prepare_image,
)

from .specs import SPECS

HERE = Path(__file__).parent
ORIGINAL_PROMPT = "Convert this wireframe to HTML/Tailwind CSS. Return ONLY code."


def main() -> None:
    from google.genai import types

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", choices=["original", "studio"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--only", nargs="*", default=list(SPECS))
    args = ap.parse_args()
    load_dotenv()

    name = args.variant if args.model == DEFAULT_MODEL else f"{args.variant}-{args.model}"
    out = HERE / "outputs" / name
    out.mkdir(parents=True, exist_ok=True)
    log = out / "calls.json"
    calls = json.loads(log.read_text()) if log.exists() else {}
    prompt = ORIGINAL_PROMPT if args.variant == "original" else PROMPTS["generate"]
    generator = GeminiGenerator(model=args.model)

    for sketch in args.only:
        target = out / f"{sketch}.html"
        if target.exists():
            continue
        jpeg = prepare_image((HERE / "sketches" / f"{sketch}.png").read_bytes())
        started = time.time()
        try:
            image = types.Part.from_bytes(data=jpeg, mime_type="image/jpeg")
            html = extract_html(generator.ask([image, prompt]))
        except Exception as error:  # keep going; a missing page is visible in the results
            print(f"{sketch}: {error}", flush=True)
            continue
        target.write_text(html)
        calls[sketch] = {"seconds": round(time.time() - started, 1), "model": args.model}
        log.write_text(json.dumps(calls, indent=2))
        print(f"{sketch}: {calls[sketch]['seconds']}s", flush=True)


if __name__ == "__main__":
    main()

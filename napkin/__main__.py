"""Start the studio, or convert one sketch from the command line.

python -m napkin                       # http://127.0.0.1:8000
python -m napkin sketch.jpg -o page.html
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .generator import BadImage, GeminiGenerator, GenerationError, prepare_image


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sketch", type=Path, nargs="?")
    ap.add_argument("-o", "--output", type=Path, default=Path("index.html"))
    ap.add_argument("--check", action="store_true", help="render the page and have Gemini fix it")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    load_dotenv()

    if args.sketch is None:
        import uvicorn

        uvicorn.run("napkin.server:app", host="127.0.0.1", port=args.port)
        return 0
    try:
        generator = GeminiGenerator()
        jpeg = prepare_image(args.sketch.read_bytes())
        html = generator.generate(jpeg)
        if args.check:
            from .selfcheck import self_correct

            html, changed = self_correct(generator, jpeg, html)
            print(f"Self-check: {'fixed differences' if changed else 'no changes'}")
    except (BadImage, GenerationError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    args.output.write_text(html)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

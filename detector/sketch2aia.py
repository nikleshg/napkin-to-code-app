"""Download Sketch2aia, a set of photographed hand-drawn app screens with labelled boxes.

python -m detector.sketch2aia

Data by Baulé, Gresse von Wangenheim and von Wangenheim (UFSC, 2019), CC BY-NC-SA 4.0. It is
used here only to measure the detector, never to train it, and is not redistributed.
"""

from __future__ import annotations

import base64
import concurrent.futures as futures
import io
import json
import random
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
from PIL import Image

HOST = "https://arquivos.ufsc.br"
SHARE = "4592545e03a34ae2836c"
RAW = Path("data/sketch2aia/raw")
OUT = Path("data/sketch2aia")
NAMES = {"Button": "button", "TextBox": "input", "Image": "image", "Label": "text"}
UNSCORED = {"CheckBox", "Switch", "Slider", "ListPicker", "Map"}  # no matching class here
DEV_PAGES = 80
MAX_SIDE = 1280


def get(url: str) -> bytes:
    context = ssl.create_default_context(cafile=certifi.where())
    request = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(request, timeout=120, context=context) as response:
        return response.read()


def listing(path: str):
    query = urllib.parse.quote(path)
    reply = json.loads(get(f"{HOST}/api/v2.1/share-links/{SHARE}/dirents/?path={query}"))
    for entry in reply["dirent_list"]:
        if entry["is_dir"]:
            yield from listing(entry["folder_path"])
        else:
            yield entry["file_path"], entry["size"]


def fetch(item) -> None:
    path, size = item
    target = (RAW / path.lstrip("/")).resolve()
    if not target.is_relative_to(RAW.resolve()):
        raise ValueError(f"Unsafe path from the server: {path}")
    if target.exists() and target.stat().st_size == size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(get(f"{HOST}/d/{SHARE}/files/?p={urllib.parse.quote(path)}&dl=1"))


def convert(source: Path) -> dict | None:
    """One labelme file -> a resized JPEG and its boxes in the new pixel coordinates."""
    note = json.loads(source.read_text())
    if not note.get("imageData") or not note.get("shapes"):
        return None
    image = Image.open(io.BytesIO(base64.b64decode(note["imageData"]))).convert("RGB")
    factor = min(1.0, MAX_SIDE / max(image.size))
    image = image.resize((round(image.width * factor), round(image.height * factor)))
    boxes, ignore = [], []
    for shape in note["shapes"]:
        (ax, ay), (bx, by) = shape["points"][:2]
        box = [v * factor for v in (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))]
        if shape["label"] in NAMES:
            boxes.append([NAMES[shape["label"]], *box])
        elif shape["label"] in UNSCORED:
            ignore.append(box)
    name = f"images/{source.parent.name}-{source.stem}.jpg"
    (OUT / name).parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT / name, quality=92)
    return {"file": name, "boxes": boxes, "ignore": ignore}


def main() -> None:
    with futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, listing("/")))
    # The authors only partly labelled their third folder, so just their two labelled sets.
    sources = sorted(p for p in RAW.rglob("*.json") if p.parent.name in ("train", "val"))
    pages = [page for page in map(convert, sources) if page]
    random.Random(0).shuffle(pages)
    split = {"dev": pages[:DEV_PAGES], "test": pages[DEV_PAGES:]}
    (OUT / "annotations.json").write_text(json.dumps(split))
    print({name: len(value) for name, value in split.items()})


if __name__ == "__main__":
    main()

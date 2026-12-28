"""The browser helpers, run with node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from napkin.generator import extract_html

LIB = (Path(__file__).resolve().parents[1] / "web" / "lib.js").as_uri()
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")


def node(expression: str, value: str):
    script = (
        f'import {{ extractHtml, guardPreview }} from "{LIB}";'
        f"const v = JSON.parse(process.argv[1]); console.log(JSON.stringify({expression}));"
    )
    out = subprocess.run(
        ["node", "--input-type=module", "-e", script, json.dumps(value)],
        capture_output=True,
        check=True,
        text=True,
    )
    return json.loads(out.stdout)


def test_javascript_extracts_like_python():
    reply = "Sure:\n```html\n<!DOCTYPE html><html></html>\n```"
    assert node("extractHtml(v)", reply) == extract_html(reply)


def test_preview_policy_goes_after_the_doctype():
    guarded = node("guardPreview(v)", "<!DOCTYPE html><html></html>")
    assert guarded.startswith('<!DOCTYPE html><meta http-equiv="Content-Security-Policy"')
    assert "default-src 'none'" in guarded

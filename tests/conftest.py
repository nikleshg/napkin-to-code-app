import io

import pytest
from PIL import Image


@pytest.fixture
def png() -> bytes:
    out = io.BytesIO()
    Image.new("RGBA", (400, 300), (0, 0, 0, 0)).save(out, "PNG")
    return out.getvalue()

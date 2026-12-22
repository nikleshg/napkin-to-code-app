# Napkin-to-Code

Turn a photo of a hand-drawn wireframe into a working HTML page styled with Tailwind CSS.

## How it works

1. You upload a sketch in the Streamlit app (`app.py`).
2. The app sends it to a FastAPI backend (`backend.py`).
3. The backend asks Gemini 2.5 Flash to turn the image into HTML.
4. The app renders the result on the page.

## Setup

You need Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your key to .env
```

## Run

Start the backend:

```bash
uvicorn backend:app
```

In a second terminal, start the app:

```bash
source .venv/bin/activate
streamlit run app.py
```

## Command-line version

`python builder.py` converts `test_sketch.jpg` into `index.html`. It uses a more detailed prompt than the web app. It opens the file automatically on macOS.

## Limitations

- Output varies between runs and may not match the sketch exactly.
- Runs locally only. The app expects the backend at `127.0.0.1:8000`.

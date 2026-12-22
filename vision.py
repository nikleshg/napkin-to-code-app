import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()

def generate_code_from_sketch(image_path):
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    image = Image.open(image_path)

    prompt = """
    You are an expert Frontend Engineer.
    Look at this hand-drawn wireframe sketch and convert it into a single, modern HTML file.

    Rules:
    1. Use Tailwind CSS (via CDN) for styling. Make it look professional.
    2. If you see a box with an 'X' or 'Image', use a placeholder image from https://placehold.co (for example https://placehold.co/600x400).
    3. If you see a button, make it look clickable (hover effects).
    4. Return ONLY the raw HTML code. Do NOT wrap it in markdown (no ```html).
    5. Do not include explanations. Just the code.
    """

    print("Designing Website")
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[image, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="text/plain"
        )
    )

    return response.text

# Test block (Optional)
if __name__ == "__main__":
    print(generate_code_from_sketch("test_sketch.jpg"))
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types
from PIL import Image
import io
import os
from dotenv import load_dotenv

app = FastAPI()
load_dotenv()

class CodeResponse(BaseModel):
    html_code: str
    message: str

def get_gemini_code(image_bytes):
    try:
        api_key = os.getenv("GOOGLE_API_KEY")
        client = genai.Client(api_key=api_key)

        # Convert bytes back to an image
        image = Image.open(io.BytesIO(image_bytes))

        prompt = "Convert this wireframe to HTML/Tailwind CSS. Return ONLY code."

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[image, prompt],
            config=types.GenerateContentConfig(response_mime_type="text/plain")
        )
        return response.text.replace("```html", "").replace("```", "").strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 4. The Endpoint (The Doorway)
@app.post("/generate", response_model=CodeResponse)
async def generate_endpoint(file: UploadFile = File(...)):
    image_bytes = await file.read()
    generated_html = get_gemini_code(image_bytes)
    return {"html_code": generated_html, "message": "Success"}

@app.get("/")
def home():
    return {"status": "Backend is running", "service": "Napkin-to-Code API"}
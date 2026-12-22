import streamlit as st
import requests
from PIL import Image

st.set_page_config(page_title="Napkin-to-Code", layout="wide")
st.title("Napkin-to-Code")

uploaded_file = st.file_uploader("Upload Sketch", type=["jpg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, width=300)

    if st.button("Generate"):
        with st.spinner("Sending image to Backend Server..."):
            try:

                uploaded_file.seek(0)
                files = {"file": ("image.jpg", uploaded_file, "image/jpeg")}

                response = requests.post("http://127.0.0.1:8000/generate", files=files)

                if response.status_code == 200:
                    data = response.json()
                    html_code = data["html_code"]
                    st.success("Backend processed the image!")
                    st.components.v1.html(html_code, height=600, scrolling=True)
                else:
                    st.error(f"Backend Error: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("Could not connect to backend! Is 'uvicorn backend:app' running?")
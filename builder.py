from vision import generate_code_from_sketch
import os
import time

def build_website():
    # 1. Look for the file
    image_file = "test_sketch.jpg"
    if not os.path.exists(image_file):
        print(f"Error: Please put a file named '{image_file}' in this folder.")
        return

    # 2. Generate Code
    try:
        html_code = generate_code_from_sketch(image_file)

        # Security/Cleanup: Remove markdown tags if the AI ignores our instructions
        clean_code = html_code.replace("```html", "").replace("```", "").strip()

        # 3. Save to file
        output_filename = "index.html"
        with open(output_filename, "w") as f:
            f.write(clean_code)

        print(f"\n Website built.")
        print(f"👉 Open this file in Chrome: {os.path.abspath(output_filename)}")

        os.system(f"open {output_filename}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    build_website()
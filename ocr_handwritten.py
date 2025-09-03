import subprocess
import csv
import pytesseract
from PIL import Image
import sys

# Usage: python ocr_handwritten.py <image_path>

def recognize_text(image_path):
    # Open image
    img = Image.open(image_path)
    # Recognize text using Tesseract
    text = pytesseract.image_to_string(img, lang='lat')  # 'lat' for Latin, may need to install language data
    # Get bounding boxes for each word
    boxes = pytesseract.image_to_data(img, lang='lat', output_type=pytesseract.Output.DICT)
    return text, boxes, img

import os

if __name__ == "__main__":
    images_dir = "images"
    if not os.path.isdir(images_dir):
        print(f"Directory '{images_dir}' not found.")
        sys.exit(1)

    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    if not image_files:
        print(f"No image files found in '{images_dir}'.")
        sys.exit(1)

    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "recognized_text.csv")
    with open(csv_path, "w", newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["image_file", "recognized_text"])

        for image_file in image_files:
            image_path = os.path.join(images_dir, image_file)
            print(f"Recognizing text from: {image_path}")
            text, boxes, img = recognize_text(image_path)
            print("Recognized text:\n", text)
            print("-"*40)

            # Draw recognized text on image
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(img)
            font = ImageFont.load_default()
            n_boxes = len(boxes['level'])
            for i in range(n_boxes):
                if int(boxes['conf'][i]) > 0 and boxes['text'][i].strip():
                    (x, y, w, h) = (boxes['left'][i], boxes['top'][i], boxes['width'][i], boxes['height'][i])
                    draw.rectangle([x, y, x + w, y + h], outline='red', width=2)
                    draw.text((x, y - 10), boxes['text'][i], fill='blue', font=font)

            output_path = os.path.join(output_dir, f"annotated_{image_file}")
            # Convert to RGB if image has alpha channel and saving as JPEG
            if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
                if img.mode == 'RGBA' or img.mode == 'LA':
                    img = img.convert('RGB')
            img.save(output_path)
            print(f"Annotated image saved to: {output_path}")

            # Open image in default viewer (Windows)
            try:
                subprocess.Popen(["start", output_path], shell=True)
            except Exception as e:
                print(f"Could not open image: {e}")

            # Prompt user to edit recognized text
            print("Edit the recognized text below. Press Enter when done.")
            edited_text = input(text + "\n> ")
            if not edited_text.strip():
                edited_text = text
            writer.writerow([image_file, edited_text])
            print("Saved edited text.")

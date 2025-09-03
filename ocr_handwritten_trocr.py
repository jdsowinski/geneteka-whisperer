from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import os
import torch

# Load TrOCR model and processor
processor = TrOCRProcessor.from_pretrained('dh-unibe/trocr-essoins-middle-latin')
model = VisionEncoderDecoderModel.from_pretrained('dh-unibe/trocr-essoins-middle-latin')

images_dir = "images"
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

for image_file in image_files:
    image_path = os.path.join(images_dir, image_file)
    print(f"Recognizing handwritten text from: {image_path}")
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print("Recognized text:\n", generated_text)
    print("-"*40)
    # Save recognized text to file
    with open(os.path.join(output_dir, f"{image_file}_trocr.txt"), "w", encoding="utf-8") as f:
        f.write(generated_text)
    print(f"Saved recognized text to: {os.path.join(output_dir, f'{image_file}_trocr.txt')}")

from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import os
import torch

# Table layout parameters (estimated from example)
NUM_ROWS = 3
NUM_COLS = 7
ROW_HEIGHT = 60  # pixels
COL_WIDTHS = [40, 40, 60, 180, 60, 180, 180]  # example widths, adjust as needed
START_X = 0
START_Y = 0

# Load TrOCR model and processor
processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')

image_path = "images/033.jpg"  # update to your image path
image = Image.open(image_path).convert("RGB")

# Calculate column start positions
col_starts = [START_X]
for w in COL_WIDTHS[:-1]:
    col_starts.append(col_starts[-1] + w)

output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

results = []
for row in range(NUM_ROWS):
    y1 = START_Y + row * ROW_HEIGHT
    y2 = y1 + ROW_HEIGHT
    row_result = []
    for col in range(NUM_COLS):
        x1 = col_starts[col]
        x2 = x1 + COL_WIDTHS[col]
        cell_img = image.crop((x1, y1, x2, y2))
        pixel_values = processor(images=cell_img, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values)
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        row_result.append(generated_text)
        # Optionally save cell image and text
        cell_img.save(os.path.join(output_dir, f"cell_r{row}_c{col}.jpg"))
        with open(os.path.join(output_dir, f"cell_r{row}_c{col}.txt"), "w", encoding="utf-8") as f:
            f.write(generated_text)
    results.append(row_result)

# Print table
for row in results:
    print(" | ".join(row))

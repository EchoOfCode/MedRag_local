import os
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from paddleocr import PaddleOCR

# Setup
IMAGE_FOLDER = "E:/MedRAG_Local/handwriting_test/"
output_file = "ocr_results.txt"

# TrOCR Setup
trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

# PaddleOCR Setup
paddle_ocr = PaddleOCR(use_textline_orientation=True, lang='en', text_det_box_thresh=0.3)

# Result file
with open(output_file, "w", encoding="utf-8") as out:
    for file in os.listdir(IMAGE_FOLDER):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(IMAGE_FOLDER, file)
            image = Image.open(image_path).convert("RGB")

            # TrOCR
            trocr_input = trocr_processor(images=image, return_tensors="pt").pixel_values
            trocr_output_ids = trocr_model.generate(trocr_input)
            trocr_text = trocr_processor.batch_decode(trocr_output_ids, skip_special_tokens=True)[0]

            # PaddleOCR
            paddle_result = paddle_ocr.predict(image_path)
            paddle_text = "\n".join([line[1][0] for block in paddle_result for line in block])

            # Write to file
            out.write(f"\n=== File: {file} ===\n")
            out.write("[TrOCR Output]\n")
            out.write(trocr_text.strip() + "\n")
            out.write("[PaddleOCR Output]\n")
            out.write(paddle_text.strip() + "\n")
            out.write("=" * 40 + "\n")

print("✅ Comparison done. Check ocr_results.txt")

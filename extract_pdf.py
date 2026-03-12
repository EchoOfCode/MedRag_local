from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import fitz  # PyMuPDF
import torch
import io

# Load TrOCR once
ocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
ocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
device = "cuda" if torch.cuda.is_available() else "cpu"
ocr_model.to(device)

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    extracted_text = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=300)  # High-res for better OCR
        image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

        # OCR with TrOCR
        pixel_values = ocr_processor(images=image, return_tensors="pt").pixel_values.to(device)
        generated_ids = ocr_model.generate(pixel_values)
        text = ocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        extracted_text.append(text)

    return "\n".join(extracted_text)
    
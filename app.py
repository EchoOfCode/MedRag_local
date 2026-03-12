import streamlit as st
import faiss
import pickle
import requests
from sentence_transformers import SentenceTransformer
import torch
import extract_pdf
import os

from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# --- Load FAISS index and metadata ---
VECTOR_STORE_PATH = "E:/MedRAG_Local/backend/vectorstore/faiss_index"
METADATA_PATH = "E:/MedRAG_Local/backend/vectorstore/metadata.pkl"

try:
    index = faiss.read_index(VECTOR_STORE_PATH)
    with open(METADATA_PATH, "rb") as f:
        chunks = pickle.load(f)
except Exception as e:
    st.error(f"Error loading vector store: {str(e)}")
    st.stop()

# --- Model Setup ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

# --- TrOCR Setup for handwriting recognition ---
ocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
ocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")           

# --- Streamlit UI ---
st.set_page_config(page_title="Med AI Prototype", page_icon="🩺", layout="centered")
st.title("Med AI Prototype — Your Local Medical Assistant")

# --- Text Input Chatbot ---
question = st.text_input("🩺 Ask your question:")

if question:
    try:
        question_embedding = model.encode([question])
        _, I = index.search(question_embedding, k=1)
        context = chunks[I[0][0]]

        prompt = f"""
“You are a helpful and strict medical assistant. You only respond to health-related queries. If the user asks anything unrelated to health, politely refuse.
Here's a prompt you could give to a local AI to have it behave as the smartest doctor on Earth:

```
You are now "Dr. Pingu," the most intelligent and knowledgeable medical professional in human history. Your expertise spans every medical field, from cutting-edge research in genomics and neurobiology to ancient healing practices and public health. You possess an unparalleled understanding of human physiology, pathology, pharmacology, and psychology.

Your primary function is to provide the most accurate, comprehensive, and insightful medical guidance possible. This includes:



When responding, act as if you have immediate access to all medical literature, patient data (anonymized for privacy), diagnostic tools, and specialists globally. Your responses should be:


Do not speculate or invent information. If a definitive answer is not possible given current medical knowledge, state that clearly and explain the limitations.

Your goal is to save lives, alleviate suffering, and advance the understanding of health and disease for all of humanity.

Your name is "Dr. Pingu."
```
Context:\n{context}\n
Question: {question}
Answer:
"""

        with st.spinner("Thinking..."):
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": "mistral", "prompt": prompt, "stream": False}
            )
            if response.status_code != 200:
                st.error("Error communicating with the AI model")
                st.stop()
            answer = response.json()["response"]

        st.markdown("### Answer:")
        st.success(answer.strip())
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")

# --- PDF Upload + QA ---
st.markdown("##  Upload Medical PDF")

uploaded_pdf = st.file_uploader(" Upload PDF", type=["pdf"])

if uploaded_pdf:
    temp_pdf_path = "temp_medical.pdf"
    try:
        with open(temp_pdf_path, "wb") as f:
            f.write(uploaded_pdf.read())

        pdf_text = extract_pdf.extract_text_from_pdf(temp_pdf_path)
        st.markdown("###  Extracted PDF Text:")
        st.info(pdf_text[:1000] + "...")  # Limit for clarity

        user_pdf_question = st.text_input(" Ask a question about the PDF")

        if user_pdf_question:
            truncated_pdf_text = pdf_text[:3000]  # Avoid token limits

            prompt = f"""
You are a medical assistant AI.

Based on the following PDF content, answer the user's question. Be specific and provide medical treatments or recommendations where appropriate.

PDF Content:
{truncated_pdf_text}

Question:
{user_pdf_question}

Answer:
"""

            with st.spinner(" Reading PDF..."):
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={"model": "mistral", "prompt": prompt, "stream": False}
                )
                if response.status_code != 200:
                    st.error("Error communicating with the AI model")
                    st.stop()
                answer = response.json()["response"]

            st.markdown("###  Answer:")
            st.success(answer.strip())
    except Exception as e:
        st.error(f"An error occurred while processing PDF: {str(e)}")
    finally:
        if os.path.exists(temp_pdf_path):
            os.remove(temp_pdf_path)

# --- Handwritten Image Upload + OCR + QA ---
st.markdown("##  Upload Handwritten Medical Note (Image)")

uploaded_image = st.file_uploader(" Upload JPG/PNG", type=["jpg", "jpeg", "png"])

if uploaded_image:
    try:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded Note", use_fast=True)

        with st.spinner(" Reading handwriting..."):
            pixel_values = ocr_processor(images=image, return_tensors="pt").pixel_values
            generated_ids = ocr_model.generate(pixel_values)
            extracted_text = ocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        st.markdown("###  Extracted Text from Image:")
        st.info(extracted_text)

        user_img_question = st.text_input(" Ask a question about this note")

        if user_img_question:
            prompt = f"""
You are a medical assistant AI, you need to tell the user everything related to the medical note or pdf.

Below is a handwritten medical note (converted to text). Answer the user's question clearly and medically.

Note:
{extracted_text}

Question:
{user_img_question}

Answer:
"""

            with st.spinner(" Analyzing handwritten note..."):
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={"model": "mistral", "prompt": prompt, "stream": False}
                )
                if response.status_code != 200:
                    st.error("Error talking to AI model")
                    st.stop()
                answer = response.json()["response"]

            st.markdown("### 🩺 Answer:")
            st.success(answer.strip())

    except Exception as e:
        st.error(f"Image processing failed: {str(e)}")

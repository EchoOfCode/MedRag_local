# Med AI Prototype — Your Local Medical Assistant 🩺

A powerful, entirely local medical assistant prototype powered by Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG). This application provides medical insights using conversational AI, context-aware answering based on custom medical data stores, and Optical Character Recognition (OCR) for understanding both medical PDFs and handwritten notes.

## Key Features

1. **Local Medical Chatbot Assistant** 
   - Ask any medical or health-related questions.
   - Built on a strict prompt, acting as "Dr. Pingu" — answering only medical queries factually and comprehensively.
   - Powered locally by **Ollama** running the `mistral` model, ensuring complete privacy as queries don't leave your machine.
   - Uses **FAISS** index and **SentenceTransformers** (`all-MiniLM-L6-v2`) to pull exact context from a pre-built medical knowledge base (vector store).

2. **PDF Read & Question-Answering** 
   - Upload any medical PDF documents directly.
   - Extracts semantic text via high-resolution rendering and **OCR via TrOCR** (`microsoft/trocr-base-handwritten`).
   - Chat naturally with the AI about the specifics of the uploaded PDF content.

3. **Handwritten Medical Note Recognition (OCR)** 
   - Upload images (`.jpg`, `.png`) of handwritten doctor prescriptions, clinical notes, or medical records.
   - Cutting-edge handwriting recognition powered by the **TrOCR** vision-encoder-decoder model.
   - A dedicated prompt setup allows you to query the AI specifically regarding the transcribed handwritten text to make sense of prescriptions or complex physician notes.

##  Tech Stack
- **Frontend / UI**: [Streamlit](https://streamlit.io/)
- **Large Language Model (LLM)**: [Ollama](https://ollama.ai/) (`mistral` local instance)
- **Vector Database**: [FAISS](https://faiss.ai/) (Facebook AI Similarity Search)
- **Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Computer Vision & OCR**: Hugging Face `transformers` (`microsoft/trocr-base-handwritten`), `Pillow`
- **PDF Processing**: `PyMuPDF` (`fitz`)

---

##  Prerequisites

Before you start, make sure you have the following installed on your machine:
- **Python 3.10+** (Tested with `venv310`)
- **[Ollama](https://ollama.ai/)** installed and running on your system.

---

##  Installation & Setup

1. **Clone or Download the Repository**
   Navigate to the project root directory:
   ```bash
   cd e:/MedRAG_Local
   ```

2. **Set up a Python Virtual Environment** (Recommended)
   ```bash
   python -m venv venv
   # Activate the virtual environment:
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install the Requirements**
   Install the required Python packages from the `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

4. **Pull the Local LLM Model via Ollama**
   In a separate terminal, pull the model being used by the application (`mistral`), and ensure the Ollama API server is running locally (default: `http://localhost:11434`):
   ```bash
   ollama pull mistral
   ollama serve
   ```

5. **(Optional) Generate the Vector Database**
   If you have raw data and wish to build your own custom medical FAISS knowledge base: run the respective indexing scripts available in your directory:
   ```bash
   python scripts/embed_and_index.py
   # or
   python backend/create_vectorstore.py
   ```
   *(Ensure the output directory matches the path defined in `app.py`: `E:/MedRAG_Local/backend/vectorstore/faiss_index`)*.

---

##  Usage

To run the application, ensure the Ollama service is active. Then, from the root of the project, execute:

```bash
streamlit run app.py
```

The Streamlit interface will launch in your default web browser (typically at `http://localhost:8501`).

### How to Use the App:
- **Text Chat:** Simply type a medical question into the input bar. The app searches the FAISS index to append relevant medical context before querying Mistral.
- **Upload PDF:** Scroll down to the PDF section, upload a file, wait for extraction, and then use the subsequent input box to query only the context found in that PDF.
- **Upload Image Note:** Scroll to the handwritten note section, drop an image, wait for the OCR to transcribe the image to text, and ask follow-up queries.

---

##  Project Structure

```text
MedRAG_Local/
│
├── app.py                     # Main Streamlit Application entrypoint.
├── extract_pdf.py             # Script handling PDF page ingestion & OCR extraction.
├── requirements.txt           # Python dependency list.
├── package.json               # Node dependencies.
├── package-lock.json
│
├── backend/                   # Backend logic for knowledge parsing & embeddings.
│   ├── create_vectorstore.py  # Logic to chunk, embed, and dump FAISS indexes.
│   └── vectorstore/           # Directory holding `.pkl` metadata and `faiss_index`.
│
├── scripts/
│   └── embed_and_index.py     # Standalone alternative script for indexing data.
│
├── .streamlit/                # Streamlit configuration settings.
├── notebooks/                 # Jupyter Notebooks for local experimentation.
├── handwriting_test/          # Sample images for testing the TrOCR implementation.
└── Phone_call_based/          # Extension/Module for phone-call-based integrations.
```

---

##  Disclaimer
**For Educational and Informational Purposes Only.** 
This prototype is driven by AI models which can confidently hallucinate. It is intended to assist and demonstrate the utility of GenAI in the medical context, but should **never** replace the judgment, diagnosis, or advice of a qualified human healthcare professional.

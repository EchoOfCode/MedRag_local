import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer

DATA_FILE = "E:/MedRAG_Local/backend/data/med_notes.txt"
INDEX_PATH = "E:/MedRAG_Local/backend/vectorstore/faiss_index"
META_PATH = "E:/MedRAG_Local/backend/vectorstore/metadata.pkl"

with open(DATA_FILE, 'r', encoding='utf-8') as f:
    text = f.read()

# Split into sentences/paragraphs
chunks = [chunk.strip() for chunk in text.split('\n') if chunk.strip()]

# Create embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(chunks)

# Create FAISS index
dimension = embeddings[0].shape[0]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index and metadata
os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
faiss.write_index(index, INDEX_PATH)
with open(META_PATH, "wb") as f:
    pickle.dump(chunks, f)

print("✅ FAISS index created!")

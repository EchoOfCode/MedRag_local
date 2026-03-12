import os
from sentence_transformers import SentenceTransformer
import faiss
import pickle

# 1. Paths
DATA_PATH = "E:/MedRAG_Local/backend/data/medical_knowledge.txt"
VECTOR_STORE_PATH = "E:/MedRAG_Local/backend/vectorstore/faiss_index"
METADATA_PATH = "E:/MedRAG_Local/backend/vectorstore/metadata.pkl"

# 2. Load model (this works offline after downloading once)
print("🔍 Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')  # Small but great

# 3. Load and split data
print("📚 Reading medical knowledge...")
with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# Optional: Split text into paragraphs or sections
chunks = [chunk.strip() for chunk in text.split("###") if chunk.strip()]

# 4. Generate embeddings
print(f"📡 Creating embeddings for {len(chunks)} chunks...")
embeddings = model.encode(chunks)

# 5. Store embeddings in FAISS
dimension = embeddings[0].shape[0]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save the FAISS index
faiss.write_index(index, VECTOR_STORE_PATH)

# Save metadata for later retrieval (like text chunks)
with open(METADATA_PATH, "wb") as f:
    pickle.dump(chunks, f)

print("✅ FAISS index created and saved successfully!")

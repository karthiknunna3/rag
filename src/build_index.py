"""
Step 1 of the RAG pipeline: 
- Load topic notes from data/de_notes.txt
- Convert each topic into an embedding vector
- Store those vectors in a FAISS index for fast similarity search
"""

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

DATA_PATH = "data/de_notes.txt"
INDEX_PATH = "vector_store/notes.index"
METADATA_PATH = "vector_store/notes_metadata.pkl"

def load_notes(path):
    """Each line in the file is one record: 'Topic: description text'"""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ":" in line:
                topic, desc = line.split(":", 1)
                records.append({"topic": topic.strip(), "text": line})
    return records

def main():
    print("Loading notes...")
    records = load_notes(DATA_PATH)
    print(f"Loaded {len(records)} records.")

    print("Loading embedding model (first run downloads ~80MB, be patient)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [r["text"] for r in records]
    print("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    print(f"Embedding shape: {embeddings.shape}")  # (23, 384) expected

    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)  # L2 = Euclidean distance
    index.add(embeddings)

    print(f"Index now contains {index.ntotal} vectors.")

    # Save the index and the original text records (so we can map results back)
    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(records, f)

    print(f"Saved index -> {INDEX_PATH}")
    print(f"Saved metadata -> {METADATA_PATH}")

if __name__ == "__main__":
    main()
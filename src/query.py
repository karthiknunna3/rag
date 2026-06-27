"""
Step 2 of the RAG pipeline:
- Take a user question
- Embed it using the SAME model used to build the index
- Search the FAISS index for the most similar notes
- Print the top matches (this is "retrieval" - the "R" in RAG)
"""

from sentence_transformers import SentenceTransformer
import faiss
import pickle

INDEX_PATH = "vector_store/notes.index"
METADATA_PATH = "vector_store/notes_metadata.pkl"
TOP_K = 3  # how many matches to retrieve

def main():
    print("Loading model and index...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(INDEX_PATH)

    with open(METADATA_PATH, "rb") as f:
        records = pickle.load(f)

    print(f"Index loaded with {index.ntotal} vectors.\n")

    while True:
        query = input("Ask a question (or type 'exit'): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        # Embed the question the same way we embedded the notes
        query_vector = model.encode([query]).astype("float32")

        # Search FAISS for the closest TOP_K vectors
        distances, indices = index.search(query_vector, TOP_K)

        print(f"\nTop {TOP_K} matches:")
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
            record = records[idx]
            print(f"\n#{rank} | topic: {record['topic']} | distance: {dist:.4f}")
            print(f"   {record['text'][:200]}...")
        print("\n" + "-" * 60 + "\n")

if __name__ == "__main__":
    main()
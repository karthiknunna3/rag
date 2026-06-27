"""
The complete RAG pipeline:
1. Take a user question
2. Retrieve the most relevant notes from FAISS (Retrieval)
3. Hand those notes + the question to Gemini (Augmented Generation)
4. Print a grounded, generated answer
"""

import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from google import genai

# Load GEMINI_API_KEY from .env into environment variables
load_dotenv()

INDEX_PATH = "vector_store/notes.index"
METADATA_PATH = "vector_store/notes_metadata.pkl"
TOP_K = 3

def retrieve(query, model, index, records, top_k=TOP_K):
    """Embed the query and find the most similar notes."""
    query_vector = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vector, top_k)
    results = [records[idx] for idx in indices[0]]
    return results

def build_prompt(query, retrieved_notes):
    """Combine retrieved context + question into one prompt for the LLM."""
    context = "\n\n".join(f"- {note['text']}" for note in retrieved_notes)
    prompt = f"""You are an assistant answering questions about a data engineer's
technical experience, based ONLY on the notes provided below.
If the notes don't contain enough information, say so honestly.

Relevant notes:
{context}

Question: {query}

Answer clearly and concisely, in first person, as if the data engineer is answering."""
    return prompt

def main():
    print("Loading model and index...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(INDEX_PATH)
    with open(METADATA_PATH, "rb") as f:
        records = pickle.load(f)

    client = genai.Client()  # reads GEMINI_API_KEY from environment automatically

    print(f"Ready. Index has {index.ntotal} notes.\n")

    while True:
        query = input("Ask a question (or type 'exit'): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        retrieved = retrieve(query, embed_model, index, records)
        prompt = build_prompt(query, retrieved)

        print("\nGenerating answer...\n")
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )

        print("ANSWER:")
        print(response.text)
        print("\n(Based on notes: " + ", ".join(r["topic"] for r in retrieved) + ")")
        print("-" * 60 + "\n")

if __name__ == "__main__":
    main()
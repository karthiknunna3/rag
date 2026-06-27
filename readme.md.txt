# RAG-based DE Notes Q&A System

A local Retrieval-Augmented Generation (RAG) pipeline that answers questions
about my data engineering experience by retrieving relevant notes via
semantic search and generating grounded answers with Gemini.

## How it works
1. **Ingestion** — 23 topic notes (AWS, GCP, Spark, Kafka, etc.) are loaded from a text file.
2. **Embedding** — Each note is converted into a 384-dim vector using `sentence-transformers` (all-MiniLM-L6-v2).
3. **Vector storage** — Embeddings are indexed in FAISS for fast similarity search.
4. **Retrieval** — A user's question is embedded the same way, and FAISS returns the top-k most semantically similar notes.
5. **Generation** — Retrieved notes + the question are passed to Google's Gemini API, which generates a grounded, first-person answer (and explicitly says when it doesn't know).

## Tech stack
- Python, FAISS, sentence-transformers, Google Gen AI SDK (Gemini)

## Setup
\`\`\`bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

Create a `.env` file with:

GEMINI_API_KEY=your_key_here


## Usage

python src/build_index.py   # builds the vector index (run once)
python src/rag.py           # ask questions interactively


## Example

Q: What is my experience with Kafka?
A: I have worked with Apache Kafka for building real-time data pipelines...
(Based on notes: Apache Kafka, Apache, PySpark)



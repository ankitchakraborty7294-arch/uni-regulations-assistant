import os
import json
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

VECTORSTORE_DIR = "vectorstore"

# Load FAISS index and metadata once
index = faiss.read_index(os.path.join(VECTORSTORE_DIR, "index.faiss"))
with open(os.path.join(VECTORSTORE_DIR, "metadata.json"), "r", encoding="utf-8") as f:
    metadata = json.load(f)


def retrieve_chunks(query: str, top_k: int = 4):
    """Embed the user's question and find the top_k most relevant chunks."""
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query
    )
    query_vec = np.array([response.embeddings[0].values], dtype="float32")
    faiss.normalize_L2(query_vec)

    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            chunk = metadata[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)
    return results


def ask_question(query: str, top_k: int = 4):
    """Retrieve relevant regulation chunks and generate a cited answer."""
    chunks = retrieve_chunks(query, top_k=top_k)

    context_parts = []
    for i, c in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i}: {c['source']}, Page {c['page']}]\n{c['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a helpful University Regulations Assistant.
Answer the student's question ONLY using the provided context from official university documents.

Rules:
1. Always cite the document name and page number (e.g., "(TPC Policies 2026-27_updated (1).pdf, Page 2)").
2. If the answer is NOT present in the context, clearly say: "I could not find this information in the uploaded university documents."
3. Keep the answer clear, accurate, and concise.

Context:
{context}

Student Question: {query}
Answer:"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return {
        "answer": response.text,
        "sources": chunks
    }


if __name__ == "__main__":
    test_q = input("Ask a question about your university documents: ")
    result = ask_question(test_q)
    print("\n--- ANSWER ---")
    print(result["answer"])
    print("\n--- SOURCES USED ---")
    for s in result["sources"]:
        print(f"- {s['source']} (Page {s['page']}) | Score: {s['score']:.3f}")
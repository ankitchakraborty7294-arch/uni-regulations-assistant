import os
import json
import time
import pymupdf
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def extract_chunks_from_pdfs():
    chunks = []
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]

    if not pdf_files:
        raise ValueError("data/ folder mein koi PDF nahi mili! Pehle PDFs daalo.")

    for filename in pdf_files:
        filepath = os.path.join(DATA_DIR, filename)
        doc = pymupdf.open(filepath)
        print(f"Reading: {filename} ({len(doc)} pages)")

        for page_num in range(len(doc)):
            text = doc[page_num].get_text("text").strip()
            if not text:
                continue

            start = 0
            while start < len(text):
                chunk_text = text[start : start + CHUNK_SIZE].strip()
                if len(chunk_text) > 50:
                    chunks.append({
                        "source": filename,
                        "page": page_num + 1,
                        "text": chunk_text
                    })
                start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def get_embeddings(texts, batch_size=45):
    all_embeddings = []
    requests_this_minute = 0

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        # Stay safely under the 100 chunks/minute free-tier limit
        if requests_this_minute + len(batch) > 90:
            print("Rate limit se bachne ke liye 65 seconds wait kar rahe hain...")
            time.sleep(65)
            requests_this_minute = 0

        while True:
            try:
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch
                )
                for emb in response.embeddings:
                    all_embeddings.append(emb.values)
                requests_this_minute += len(batch)
                print(f"Embedded {min(i + batch_size, len(texts))}/{len(texts)} chunks...")
                break
            except ClientError as e:
                if "429" in str(e):
                    print("429 Rate limit hit! 65 seconds baad retry ho raha hai...")
                    time.sleep(65)
                    requests_this_minute = 0
                else:
                    raise e

    return np.array(all_embeddings, dtype="float32")


def main():
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)

    print("Step 1: Extracting text from PDFs...")
    chunks = extract_chunks_from_pdfs()
    print(f"Total chunks created: {len(chunks)}")

    print("Step 2: Generating embeddings via Gemini API...")
    texts = [c["text"] for c in chunks]
    embeddings = get_embeddings(texts)

    faiss.normalize_L2(embeddings)

    print("Step 3: Saving FAISS index and metadata...")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, os.path.join(VECTORSTORE_DIR, "index.faiss"))
    with open(os.path.join(VECTORSTORE_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print("Done! Vectorstore saved successfully in vectorstore/")


if __name__ == "__main__":
    main()
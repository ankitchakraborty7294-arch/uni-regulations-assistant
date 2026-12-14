# University Regulations Assistant

A Retrieval-Augmented Generation (RAG) web application for querying university regulations, academic ordinances, and placement policies. Instead of scrolling through long PDF circulars, students can ask a question in plain English and get a direct answer with exact `[filename.pdf, Page X]` citations.

Built as a mini AI product development project for the **Neural Networks and Deep Learning (NNDL) Lab**.

---

## Why We Built This

University rules—such as attendance requirements, internal/external marks distribution, and campus placement (TPC) eligibility—are scattered across multiple PDF documents. Standard keyword search (Ctrl+F) fails when a student uses slightly different wording than the official notice, and general-purpose chatbots hallucinate rules that do not apply to our institution.

This system restricts answers strictly to uploaded university PDFs. If a question cannot be answered from the indexed documents, the system refuses to answer instead of guessing.

---

## Key Features

- **Grounded Q&A with Page Citations:** Every factual claim is cited back to the exact PDF and page number (`[document.pdf, Page X]`). A post-generation regex check (`verify_citations`) strips out any hallucinated citations.
- **Relevance Threshold Guard:** Before calling the LLM, the top retrieved chunk's cosine similarity is checked against `RAG_MIN_SCORE` (default `0.60`). Off-topic or out-of-scope questions are rejected immediately without wasting an API call.
- **Live PDF Upload & Indexing:** Users can upload new university PDFs (up to 10 MB / 30 pages) directly from the sidebar. The backend extracts text, chunks it, generates embeddings, and atomically swaps the updated FAISS index in memory without blocking ongoing queries.
- **Deduplication & Query Caching:** Overlapping retrieved chunks are deduplicated using 5-word shingles (while preserving chunks that contain different numbers or negations like "not"/"never"). Repeated questions are served from a thread-safe LRU cache (100 entries).
- **Chat Export:** Conversations, along with retrieved source snippets and match scores, can be exported as a `.md` file.

---

## System Architecture

```mermaid
flowchart TD
    User([Student / Browser]) --> UI[Streamlit Frontend<br/>frontend/app.py]
    UI -->|HTTP: /ask, /upload, /health, /documents| API[FastAPI Backend<br/>backend/main.py]

    subgraph RAG [RAG Pipeline - backend/rag.py]
        direction TB
        API --> QPath[Query Path]
        QPath --> Cache[LRU Query Cache]
        Cache -->|Miss| EmbedQ[Gemini Embedding<br/>gemini-embedding-001]
        EmbedQ --> Search[FAISS Vector Search<br/>+ Deduplication]
        Search --> Guard{Score >= 0.60?}
        Guard -->|No| Refuse[Return Not Found]
        Guard -->|Yes| LLM[Gemini Generation<br/>gemini-3.5-flash-lite]
        LLM --> Cite[Citation Verification]

        API --> UPath[Live PDF Upload Path]
        UPath --> Parse[pypdf Extraction &<br/>Chunking 1000 chars]
        Parse --> EmbedD[Batch Embedding]
        EmbedD --> Swap[Clone & Atomic Swap<br/>FAISS + metadata.json]
    end

    Cite --> UI
    Refuse --> UI
    Swap --> UI
```

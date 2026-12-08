import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from backend.rag import ask_question

app = FastAPI(title="University Regulations Assistant API")

# Allow frontend (Streamlit / browser) to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 4


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "University Regulations Assistant API is running"}


@app.get("/documents")
def list_documents():
    data_dir = "data"
    if not os.path.exists(data_dir):
        return {"documents": []}
    pdfs = [f for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]
    return {"documents": pdfs}


@app.post("/ask")
def ask(req: QuestionRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask_question(question, top_k=req.top_k)
        return result
    except Exception as e:
        if "429" in str(e):
            raise HTTPException(
                status_code=429,
                detail="API rate limit reached. Please wait a minute and try again."
            )
            raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")
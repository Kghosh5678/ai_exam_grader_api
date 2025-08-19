from fastapi import FastAPI
from pydantic import BaseModel
import faiss
import json
from sentence_transformers import SentenceTransformer
import numpy as np

app = FastAPI()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
index = faiss.read_index("output/faiss_index.index")

with open("output/metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

class GradeRequest(BaseModel):
    question: str
    answer: str

@app.get("/")
def read_root():
    return {"message": "AI Exam Grader is running."}

@app.post("/grade")
def grade_answer(request: GradeRequest):
    embedding = model.encode([request.answer]).astype('float32')
    D, I = index.search(embedding, 5)

    similarities = 1 / (1 + D[0])
    max_score = float(np.max(similarities))

    if max_score > 0.75:
        grade = "A"
    elif max_score > 0.5:
        grade = "B"
    elif max_score > 0.3:
        grade = "C"
    else:
        grade = "F"

    top_matches = [metadata[i] for i in I[0]]

    return {
        "grade": grade,
        "similarity_score": round(max_score, 3),
        "top_matches": top_matches
    }

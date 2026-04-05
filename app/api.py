from fastapi import FastAPI
from pydantic import BaseModel
from src.pipeline import RAGPipeline

app = FastAPI()
rag = RAGPipeline()
rag.build("data/sample_docs.txt")


class QueryRequest(BaseModel):
    question: str


@app.post("/query")
def query_rag(req: QueryRequest):
    answer, context = rag.query(req.question)
    return {"answer": answer, "context": context}

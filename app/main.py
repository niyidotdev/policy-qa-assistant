"""FastAPI service: GET /health and POST /ask."""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app import rag

log = logging.getLogger("uvicorn.error")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["index"] = rag.Index()  # build the in-memory vector store once at startup
    yield


app = FastAPI(title="Policy Q&A Assistant", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "'question' is required (string, 1-1000 characters)"})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    log.exception("request failed")
    return JSONResponse(status_code=500, content={"error": "internal error, please try again"})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    if not req.question.strip() or len(req.question) > 1000:
        return JSONResponse(status_code=422, content={"error": "'question' must be 1-1000 characters"})
    return rag.answer_question(state["index"], req.question)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )

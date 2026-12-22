"""Web app. Run with: uvicorn ragbot.app:app"""

from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .answer import llm_enabled
from .bot import RagBot
from .ingest import UnreadableDocument

MAX_UPLOAD = 15 * 1024 * 1024
ROOT = Path(__file__).parent

app = FastAPI(title="Healthcare RAG chatbot")
bot = RagBot()
lock = Lock()


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=500)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/documents")
def documents() -> dict:
    return {
        "documents": [{"name": n, "pages": len(p)} for n, p in bot.pages.items()],
        "mode": "generated" if llm_enabled() else "extractive",
    }


@app.post("/api/documents", status_code=201)
def upload(file: UploadFile) -> dict:
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The file is larger than 15 MB")
    name = Path(file.filename or "document").name
    try:
        with lock:
            pages = bot.add(name, data)
    except UnreadableDocument as error:
        raise HTTPException(422, str(error)) from error
    return {"name": name, "pages": pages}


@app.post("/api/samples", status_code=201)
def samples() -> dict:
    files = sorted((ROOT.parent / "sample_docs").glob("*.pdf"))
    with lock:
        for path in files:
            bot.add(path.name, path.read_bytes())
    return {"added": len(files)}


@app.delete("/api/documents/{name}", status_code=204)
def delete(name: str) -> None:
    with lock:
        if name not in bot.pages:
            raise HTTPException(404, "Document not found")
        bot.remove(name)


@app.post("/api/ask")
def ask(body: Question) -> dict:
    with lock:
        return bot.ask(body.question).to_dict()

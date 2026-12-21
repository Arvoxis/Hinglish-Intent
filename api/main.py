"""HTTP API for the Hinglish support model.

Run from the project folder:  uvicorn api.main:app --port 8000
Then open http://localhost:8000 for the demo page, or /docs for the API.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

predictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    if predictor is None:  # tests put a fake one in first
        from api.predictor import Predictor

        predictor = Predictor()
    yield


app = FastAPI(title="Hinglish support intent API", lifespan=lifespan)


class Message(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=500,
        examples=["bhai order kahan hai, 2 ghante ho gaye"],
    )


class Prediction(BaseModel):
    intent: str | None
    entities: dict[str, str]
    valid: bool
    latency_ms: int


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": predictor is not None}


@app.post("/predict")
async def predict(message: Message) -> Prediction:
    # generate() blocks, so run it in a thread and keep the server responsive
    return Prediction(
        **await run_in_threadpool(predictor.predict, message.text.strip())
    )

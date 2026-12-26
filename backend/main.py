"""ResearchScope AI API. This file only handles web requests.

The machine learning code is in the src/ folder.
Run from the project folder:  python -m uvicorn backend.main:app --reload --port 8000
"""
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

# Tell Python where to find the files in src/ and backend/
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.append(str(BACKEND_DIR.parent / "src"))
sys.path.append(str(BACKEND_DIR))

from file_reader import (ABSTRACT_MAX, MAX_FILE_BYTES, TITLE_MAX,  # noqa: E402
                         ExtractionError, read_paper_file)
from model_evaluation import REPORTS_DIR, load_best_model, predict_paper  # noqa: E402

log = logging.getLogger("uvicorn.error")

# The loaded model is kept here, so it is loaded only once
saved = {"model": None, "vectorizer": None, "metadata": {}, "comparison": [], "error": None}


def load_model():
    """Load the saved model and the comparison table."""
    try:
        model, vectorizer, metadata = load_best_model()
        comparison = pd.read_csv(REPORTS_DIR / "model_comparison.csv").to_dict(orient="records")
        # One test prediction loads the NLTK data, so the first user does not wait
        predict_paper("Test title", "Test abstract about neural networks", model, vectorizer, metadata)
        saved.update(model=model, vectorizer=vectorizer, metadata=metadata,
                     comparison=comparison, error=None)
    except Exception as error:  # the API still starts, and /health shows the problem
        saved.update(model=None, error=f"{type(error).__name__}: {error}")
        log.exception("Could not load the model")


@asynccontextmanager
async def lifespan(_):
    load_model()  # runs once when the API starts
    yield


app = FastAPI(title="ResearchScope AI", version="2.0.0", lifespan=lifespan,
              description="Classifies research papers from their title and abstract.")

# Allow the React frontend to call this API
origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


# ----- Request and response formats -----

class PaperRequest(BaseModel):
    title: str
    abstract: str

    @field_validator("title")
    @classmethod
    def check_title(cls, value):
        value = value.strip()
        if len(value) < 3:
            raise ValueError("Title must be at least 3 characters.")
        if len(value) > TITLE_MAX:
            raise ValueError(f"Title must be at most {TITLE_MAX} characters.")
        return value

    @field_validator("abstract")
    @classmethod
    def check_abstract(cls, value):
        value = value.strip()
        if len(value) < 20:
            raise ValueError("Abstract must be at least 20 characters.")
        if len(value) > ABSTRACT_MAX:
            raise ValueError(f"Abstract must be at most {ABSTRACT_MAX} characters.")
        if not any(char.isalpha() for char in value):
            raise ValueError("Abstract must contain words.")
        return value


class Probability(BaseModel):
    category: str
    probability: float


class PredictionResponse(BaseModel):
    category: str
    confidence: float | None  # None when the model has no probabilities
    probabilities: list[Probability] | None
    keywords: list[str]
    model: str
    preprocessing_version: str
    preprocessing_label: str


class PaperFileResponse(BaseModel):
    filename: str
    title: str
    abstract: str
    abstract_heading_found: bool


# ----- Endpoints -----

def check_model():
    """Stop the request with a clear message when no model is loaded."""
    if saved["model"] is None:
        raise HTTPException(503, "The model is not loaded. Run the files in src/ first.")


@app.get("/")
def home():
    return {"name": "ResearchScope AI API", "status": "running", "docs": "/docs"}


@app.get("/health")
def health():
    loaded = saved["model"] is not None
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded,
            "model": saved["metadata"].get("best_model_name"),
            "preprocessing_version": saved["metadata"].get("preprocessing_version"),
            "error": saved["error"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(paper: PaperRequest):
    """Predict the category of a paper."""
    check_model()
    try:
        return predict_paper(paper.title, paper.abstract,
                             saved["model"], saved["vectorizer"], saved["metadata"])
    except Exception as error:
        log.exception("Prediction failed")
        raise HTTPException(500, f"Prediction failed: {error}") from error


@app.post("/extract", response_model=PaperFileResponse)
async def extract(file: UploadFile = File(...)):
    """Read the title and abstract from a PDF, TXT or MD file. The file is not stored."""
    data = await file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "File is too large (max 10 MB).")
    try:
        return read_paper_file(file.filename or "", data)
    except ExtractionError as error:
        raise HTTPException(422, str(error)) from error


@app.get("/models/comparison")
def models_comparison():
    check_model()
    return saved["comparison"]


@app.get("/models/best")
def models_best():
    check_model()
    return saved["metadata"]


@app.get("/categories")
def categories():
    check_model()
    return {"categories": saved["metadata"]["categories"]}

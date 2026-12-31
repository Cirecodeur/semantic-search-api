
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.services.model_manager import ModelManager

from app.schemas.embedding import EmbeddingRequest, EmbeddingResponse

from sentence_transformers.util import cos_sim

from app.schemas.similarity import (
    SimilarityRequest,
    SimilarityResponse,
)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the model lifecycle."""

    print("Starting application...")

    model_manager = ModelManager(MODEL_NAME)
    model_manager.load_model()

    app.state.model_manager = model_manager

    print("Application started successfully.")

    yield

    print("Shutting down application...")


app = FastAPI(
    title="Semantic Search API",
    description="Multilingual semantic search service.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "semantic-search-api",
    }


@app.get("/model-info")
def model_info():
    model_manager = app.state.model_manager

    return {
        "model_name": model_manager.model_name,
        "model_loaded": model_manager.model is not None,
    }

@app.post("/embeddings", response_model=EmbeddingResponse)
def generate_embeddings(request: EmbeddingRequest):
    model_manager = app.state.model_manager

    embeddings = model_manager.encode(request.texts)

    return {
        "model_name": model_manager.model_name,
        "dimensions": len(embeddings[0]),
        "embeddings": embeddings.tolist(),
    }

@app.post("/similarity", response_model=SimilarityResponse)
def calculate_similarity(request: SimilarityRequest):
    model_manager = app.state.model_manager
    model = model_manager.get_model()

    embeddings = model.encode([
        request.text1,
        request.text2,
    ])

    score = cos_sim(
        embeddings[0],
        embeddings[1],
    ).item()

    return {
        "text1": request.text1,
        "text2": request.text2,
        "similarity_score": score,
    }
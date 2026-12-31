
from pydantic import BaseModel, Field


class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(
        min_length=1,
        description="Texts to convert into embeddings."
    )


class EmbeddingResponse(BaseModel):
    model_name: str
    dimensions: int
    embeddings: list[list[float]]

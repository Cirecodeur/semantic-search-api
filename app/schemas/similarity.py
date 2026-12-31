from pydantic import BaseModel, Field


class SimilarityRequest(BaseModel):
    text1: str = Field(min_length=1)
    text2: str = Field(min_length=1)


class SimilarityResponse(BaseModel):
    text1: str
    text2: str
    similarity_score: float
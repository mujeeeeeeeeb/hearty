"""
Pydantic schemas for Hearty API.
"""
from pydantic import BaseModel, Field
from typing import List, Optional


class PredictRequest(BaseModel):
    """
    Input payload for the /predict endpoint.
    All 13 features match the UCI Heart Disease dataset columns
    that the RandomForestClassifier was trained on.
    """
    age: int = Field(..., ge=1, le=120)
    sex: int = Field(..., ge=0, le=1)
    cp: int = Field(..., ge=0, le=3)
    trestbps: int = Field(..., ge=50, le=300)
    chol: int = Field(..., ge=100, le=600)
    fbs: int = Field(..., ge=0, le=1)
    restecg: int = Field(..., ge=0, le=2)
    thalach: int = Field(..., ge=60, le=250)
    exang: int = Field(..., ge=0, le=1)
    oldpeak: float = Field(..., ge=0.0, le=10.0)
    slope: int = Field(..., ge=0, le=2)
    ca: int = Field(..., ge=0, le=4)
    thal: int = Field(..., ge=0, le=3)


class Contributor(BaseModel):
    """A single risk contributor factor."""
    name: str
    value: str
    status: str
    impact: float


class PredictResponse(BaseModel):
    """Full prediction response returned by /predict."""
    risk_percentage: float
    prediction: int
    risk_level: str
    message: str
    contributors: List[Contributor]
    recommendations: List[str]


# ---------------------------------------------------------------------------
# Chat schemas
# ---------------------------------------------------------------------------

class ConversationTurn(BaseModel):
    """A single message in the conversation history."""
    role: str = Field(..., description="'user' or 'assistant'")
    content: str


class ChatRequest(BaseModel):
    """Request body for POST /chat."""
    message: str = Field(..., min_length=1, max_length=1000)
    risk_score: Optional[float] = None
    risk_level: Optional[str] = None
    contributors: Optional[List[dict]] = None
    recommendations: Optional[List[str]] = None
    history: Optional[List[ConversationTurn]] = None


class ChatResponse(BaseModel):
    """Response from POST /chat."""
    answer: str

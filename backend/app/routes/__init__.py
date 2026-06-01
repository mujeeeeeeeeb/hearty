"""
API Routes for Hearty Backend.

Routes:
  GET  /health    →  Health-check
  POST /predict   →  Run heart disease risk prediction
  POST /chat      →  AI Health Assistant (Groq-powered)
"""
from fastapi import APIRouter, HTTPException

from app.schemas import PredictRequest, PredictResponse, ChatRequest, ChatResponse
from app.services.predictor import run_prediction
from app.services.groq_service import chat_with_assistant

router = APIRouter()


@router.get("/health", tags=["System"])
async def health_check():
    """Lightweight liveness probe."""
    return {"status": "online", "service": "Hearty AI Backend"}


@router.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    summary="Heart Disease Risk Prediction",
)
async def predict(payload: PredictRequest):
    """
    Run the RandomForestClassifier and return a structured risk assessment.
    Raises 422 automatically for invalid field types/ranges (Pydantic).
    """
    try:
        result = run_prediction(payload)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}")


@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["AI Assistant"],
    summary="AI Health Assistant Chat",
    description=(
        "Conversational AI that explains heart health results, risk factors, and lifestyle guidance. "
        "Does NOT diagnose, prescribe, or replace professional medical advice."
    ),
)
async def chat(payload: ChatRequest):
    """
    Send a message to the Hearty AI Health Assistant (powered by Groq / LLaMA 3).
    Returns an educational, supportive response contextualised to the user's results.
    """
    try:
        history = (
            [{"role": t.role, "content": t.content} for t in payload.history]
            if payload.history
            else None
        )
        answer = chat_with_assistant(
            message=payload.message,
            risk_score=payload.risk_score,
            risk_level=payload.risk_level,
            contributors=payload.contributors,
            recommendations=payload.recommendations,
            conversation_history=history,
        )
        return ChatResponse(answer=answer)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AI assistant error: {str(exc)}")

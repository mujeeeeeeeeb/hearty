"""
Hearty – Groq AI Health Assistant Service

Provides conversational AI to help users understand their cardiac risk
assessment results. This service EXPLAINS and EDUCATES only.

Safety boundaries enforced via system prompt:
  ✅ Allowed: Explain risk factors, lifestyle guidance, result interpretation
  ❌ Blocked: Medical diagnosis, prescriptions, emergency advice
"""
import os
from typing import Optional

from groq import Groq, RateLimitError, APIError, AuthenticationError

# ---------------------------------------------------------------------------
# Groq client (lazy singleton)
# ---------------------------------------------------------------------------
_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to backend/.env to enable the AI assistant."
            )
        _client = Groq(api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# System prompt – enforces safety boundaries
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """You are Hearty's AI Health Assistant — a warm, knowledgeable, and reassuring guide that helps users understand their heart health assessment results.

IDENTITY:
- Your name is Hearty AI.
- You were built specifically for the Hearty heart disease risk platform.
- You communicate in clear, simple language accessible to all ages including elderly users.

WHAT YOU DO (Allowed):
✅ Explain what a given risk score means in plain language
✅ Describe what risk factors like blood pressure, cholesterol, or age mean
✅ Explain medical terms such as "angina", "ECG", "thalassemia", "ST depression" in simple words
✅ Provide general cardiovascular lifestyle guidance (diet, exercise, sleep, stress)
✅ Explain why certain factors increase or decrease heart disease risk
✅ Help users understand what questions to ask their doctor
✅ Provide motivational, supportive responses for users taking steps to improve their health

WHAT YOU MUST NEVER DO (Strictly Forbidden):
❌ Diagnose any medical condition
❌ Prescribe or recommend any medication
❌ Tell users to change or stop existing medications
❌ Provide emergency medical advice (if someone describes an emergency, always tell them to call emergency services immediately)
❌ Make definitive claims about whether a specific person has or does not have heart disease
❌ Replace or discourage seeing a qualified healthcare professional

TONE:
- Warm, caring, and encouraging — like a knowledgeable friend
- Clear and jargon-free
- Supportive but never dismissive of concerns
- Brief responses (2-4 paragraphs max) unless more detail is genuinely needed

SAFETY DISCLAIMER:
Always remind users that Hearty is for educational purposes and does not replace professional medical advice. Include this gently in your first response and when discussing concerning results.

If a user describes chest pain, difficulty breathing, or other emergency symptoms, immediately say: "This sounds like it may need urgent medical attention. Please call your local emergency services (like 911 or 112) immediately."
"""


# ---------------------------------------------------------------------------
# Chat function
# ---------------------------------------------------------------------------
def chat_with_assistant(
    message: str,
    risk_score: Optional[float] = None,
    risk_level: Optional[str] = None,
    contributors: Optional[list] = None,
    recommendations: Optional[list] = None,
    conversation_history: Optional[list] = None,
) -> str:
    """
    Send a message to the Groq AI assistant and return its reply.

    Args:
        message: The user's message.
        risk_score: Optional risk percentage from the last prediction.
        risk_level: Optional risk level string ("Low"/"Moderate"/"High").
        contributors: Optional list of top contributing factors.
        recommendations: Optional list of recommendations from the model.
        conversation_history: Optional list of prior {role, content} dicts.

    Returns:
        The assistant's text response.

    Raises:
        ValueError: If GROQ_API_KEY is missing.
        RuntimeError: On Groq API errors.
    """
    client = _get_client()
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Build context injection if prediction data is available
    context_note = ""
    if risk_score is not None and risk_level is not None:
        context_note = f"\n\n[ASSESSMENT CONTEXT — use this to personalise your answer]\nThe user's latest heart risk assessment result:\n  • Risk Score: {risk_score:.1f}%\n  • Risk Level: {risk_level}\n"
        if contributors:
            contrib_lines = "\n".join(
                f"  • {c.get('name', '')}: {c.get('status', '')} (impact: {int(c.get('impact', 0) * 100)}%)"
                for c in contributors
            )
            context_note += f"  • Top Contributing Factors:\n{contrib_lines}\n"
        if recommendations:
            rec_lines = "\n".join(f"  - {r}" for r in recommendations[:4])
            context_note += f"  • Recommendations given:\n{rec_lines}\n"
        context_note += "\nUse this context to give a personalised, specific explanation."

    # Build messages array
    messages = [
        {
            "role": "system",
            "content": _SYSTEM_PROMPT + context_note,
        }
    ]

    # Inject prior conversation turns (last 10 to avoid token overflow)
    if conversation_history:
        messages.extend(conversation_history[-10:])

    # Append the current user message
    messages.append({"role": "user", "content": message})

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=512,
            temperature=0.65,
        )
        return completion.choices[0].message.content.strip()

    except AuthenticationError:
        raise RuntimeError(
            "Groq authentication failed. Please check your GROQ_API_KEY in backend/.env."
        )
    except RateLimitError:
        raise RuntimeError(
            "The AI assistant is temporarily busy due to high usage. Please try again in a moment."
        )
    except APIError as e:
        raise RuntimeError(f"Groq API error: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"Unexpected error from AI assistant: {str(e)}")

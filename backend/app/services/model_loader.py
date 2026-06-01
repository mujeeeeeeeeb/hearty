"""
Model loader service – loads the RandomForestClassifier once at startup
and exposes a cached singleton so routes never pay the I/O cost twice.
"""
import os
from pathlib import Path
from typing import Optional

import joblib

# Resolve the model path relative to this file's location (backend/app/services/)
_DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "model" / "heart_model.pkl"

_MODEL = None  # module-level cache


def load_model(model_path: Optional[Path] = None):
    """Load and cache the RandomForestClassifier."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    path = Path(os.getenv("MODEL_PATH", str(_DEFAULT_MODEL_PATH)))
    if not path.is_absolute():
        # If MODEL_PATH is relative, resolve from the backend root
        path = Path(__file__).resolve().parents[2] / path

    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{path}'. "
            "Ensure heart_model.pkl is placed in backend/model/."
        )

    _MODEL = joblib.load(str(path))
    return _MODEL


def get_model():
    """Return the cached model, loading it first if necessary."""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()
    return _MODEL

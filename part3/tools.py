"""Part 3's two real tools. Both load the actual saved artifacts from Part 1 and
Part 2 -- neither is a hardcoded stand-in.
"""
import json
import pathlib
import sys

import joblib
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from part1.preprocessing import FEATURE_COLUMNS
from part2.predict import predict_image as _predict_image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RETURN_RISK_MODEL_PATH = REPO_ROOT / "models" / "return_risk_model.pkl"
RETURN_RISK_METADATA_PATH = REPO_ROOT / "models" / "return_risk_metadata.json"

_return_risk_model = None
_return_risk_metadata = None


def _load_return_risk_artifacts():
    global _return_risk_model, _return_risk_metadata
    if _return_risk_model is None:
        _return_risk_model = joblib.load(RETURN_RISK_MODEL_PATH)
        _return_risk_metadata = json.loads(RETURN_RISK_METADATA_PATH.read_text(encoding="utf-8"))
    return _return_risk_model, _return_risk_metadata


def check_return_risk(order_features: dict) -> dict:
    """Loads Part 1's tuned Random Forest pipeline (models/return_risk_model.pkl) and
    returns its real predicted return probability plus a risk bucket anchored to
    t_star_rf (models/return_risk_metadata.json), NOT a fixed 0.3/0.6 split:
      Low    : probability <  t_star_rf
      Medium : t_star_rf <= probability < t_star_rf + 0.15
      High   : probability >= t_star_rf + 0.15
    """
    model, metadata = _load_return_risk_artifacts()
    t_star_rf = metadata["t_star_rf"]

    row = {col: order_features.get(col) for col in FEATURE_COLUMNS}
    X = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    probability = float(model.predict_proba(X)[0, 1])

    cut_high = t_star_rf + 0.15
    if probability < t_star_rf:
        bucket = "Low"
    elif probability < cut_high:
        bucket = "Medium"
    else:
        bucket = "High"

    return {
        "probability": probability,
        "risk_bucket": bucket,
        "t_star_rf": t_star_rf,
        "cut_points": {"low_below": t_star_rf, "high_at_or_above": cut_high},
    }


def classify_product_image(image_path: str) -> dict:
    """Loads Part 2's saved classifier (models/product_classifier.pt) and returns the
    real predicted category label plus confidence for the given .png file."""
    result = _predict_image(image_path)
    return {"label": result["label"], "confidence": result["confidence"]}

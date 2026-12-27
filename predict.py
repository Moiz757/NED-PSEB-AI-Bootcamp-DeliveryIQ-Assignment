"""Validated inference for one order or a CSV batch."""
from pathlib import Path
import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, ConfigDict
from pipeline import SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
DEFAULT_THRESHOLD = 0.35

class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    distance_km: float = Field(gt=0, le=50)
    item_count: int = Field(ge=1, le=50)
    estimated_prep_mins: float = Field(ge=1, le=120)
    is_rainy: int = Field(ge=0, le=1)
    is_peak_hour: int = Field(ge=0, le=1)

def score_order(raw_order: dict, threshold: float = DEFAULT_THRESHOLD, model=None) -> dict:
    valid = OrderInput(**raw_order)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row = add_domain_features(pd.DataFrame([valid.model_dump()]))
    probability = float(pipe.predict_proba(row[SAFE_FEATURES])[0, 1])
    return {"prob_late": round(probability, 4), "warn_late": probability >= threshold}

def score_dataframe(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD, model=None) -> pd.DataFrame:
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    required = ["distance_km", "item_count", "estimated_prep_mins", "is_rainy", "is_peak_hour"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    output = []
    for idx, row in df.iterrows():
        raw = {k: row[k] for k in required}
        try:
            scored = score_order(raw, threshold=threshold, model=pipe)
            output.append({**row.to_dict(), **scored, "status": "OK"})
        except (ValidationError, TypeError, ValueError) as exc:
            output.append({**row.to_dict(), "prob_late": None, "warn_late": None, "status": f"REJECTED: {exc}"})
    return pd.DataFrame(output)

def score_csv(csv_path: Path, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    return score_dataframe(pd.read_csv(csv_path), threshold=threshold)

if __name__ == "__main__":
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Run `python train.py` first.")
    demo = ROOT / "data" / "new_orders.csv"
    print(score_csv(demo).to_string(index=False))

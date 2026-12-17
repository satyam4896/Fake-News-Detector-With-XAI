from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from backend.app.preprocessing.format_input import format_input
from backend.app.model.predictor import RobertaPredictor, BaselinePredictor
from backend.app.xai.attention_viz import get_attention_scores
from backend.app.xai.shap_explainer import (
    get_lime_explanation,
    get_gradient_explanation,
    get_keyword_scores
)
from backend.app.preprocessing.cleaner import clean_text

router = APIRouter()

# Load models once at startup
print("Initializing models...")
roberta_predictor  = RobertaPredictor()
baseline_predictor = BaselinePredictor()
print("All models ready.")


class AnalyzeRequest(BaseModel):
    text:     str
    metadata: Optional[dict[str, str]] = Field(default=None)
    use_bert: bool = True   # kept as True for RoBERTa (same flag, new model)


@router.post("/analyze")
async def analyze(req: AnalyzeRequest):

    # --- Validation ---
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    if len(req.text) > 5000:
        raise HTTPException(status_code=400, detail="Text too long (max 5000 chars)")

    formatted = format_input(req.text, req.metadata)
    if len(formatted) > 10000:
        raise HTTPException(status_code=400, detail="Combined input too long")
    cleaned = clean_text(formatted)

    # --- Prediction ---
    if req.use_bert:
        prediction = roberta_predictor.predict(formatted)
        model_used = "RoBERTa (Fine-tuned)"
    else:
        result = baseline_predictor.predict(req.text)
        if result is None:
            raise HTTPException(status_code=503, detail="Baseline model not available")
        prediction = result
        model_used = "Baseline (TF-IDF + LR)"

    # --- XAI ---
    # 1. Attention scores (RoBERTa attention heads)
    try:
        attention_result = get_attention_scores(cleaned)
        tokens           = attention_result["tokens"]
    except Exception as e:
        print(f"Attention error: {e}")
        tokens = []

    # 2. Gradient-based word importance (RoBERTa)
    try:
        gradient_words = get_gradient_explanation(cleaned, num_features=10)
    except Exception as e:
        print(f"Gradient explanation error: {e}")
        gradient_words = []

    # 3. LIME explanation (baseline pipeline)
    try:
        lime_words = get_lime_explanation(cleaned, num_features=10)
    except Exception as e:
        print(f"LIME error: {e}")
        lime_words = []

    # 4. Keyword suspicion scoring (rule-based)
    keyword_scores = get_keyword_scores(req.text)

    # --- Response ---
    return {
        "label":           prediction["label"],
        "verdict":         prediction["verdict"],
        "fake_prob":       prediction["fake_prob"],
        "real_prob":       prediction["real_prob"],
        "confidence":      prediction["confidence"],
        "model_used":      model_used,
        "explanation_models": {"tokens": "RoBERTa", "gradient_words": "RoBERTa", "lime": "TF-IDF + Logistic Regression"},
        "limitations": "Scores are model estimates, not verified truth; missing metadata is marked unknown.",
        "tokens":          tokens,           # attention heatmap data
        "gradient_words":  gradient_words,   # roberta gradient importance
        "lime":            lime_words,        # lime word importance
        "keywords": {
            "suspicious":  keyword_scores["high"] + keyword_scores["medium"],
            "credible":    keyword_scores["credible"]
        }
    }


@router.get("/health")
async def health():
    return {
        "status":  "ok",
        "roberta": "loaded",
        "baseline": "loaded" if baseline_predictor.loaded else "not found"
    }
import numpy as np
import joblib
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification

MODEL_PATH    = "backend/saved_models/roberta_combined"
BASELINE_PATH = "backend/saved_models/baseline_lr.pkl"
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================
# LIME — works with baseline pipeline (fast, reliable)
# =============================================================
def get_lime_explanation(text: str, num_features: int = 10):
    from lime.lime_text import LimeTextExplainer

    try:
        pipeline   = joblib.load(BASELINE_PATH)
        explainer  = LimeTextExplainer(class_names=["Real", "Fake"])

        def predict_proba(texts):
            return pipeline.predict_proba(texts)

        exp = explainer.explain_instance(
            text,
            predict_proba,
            num_features=num_features,
            num_samples=500
        )

        result = []
        for word, weight in exp.as_list():
            result.append({
                "word":      word,
                "impact":    round(weight, 4),
                "direction": "fake" if weight > 0 else "real"
            })
        return result

    except Exception as e:
        print(f"LIME error: {e}")
        return []


# =============================================================
# ROBERTA GRADIENT-BASED WORD IMPORTANCE
# Replaces SHAP for transformer models — much faster, same insight
# =============================================================
_tokenizer = None
_model     = None

def _load_roberta():
    global _tokenizer, _model
    if _tokenizer is None:
        print("Loading RoBERTa for gradient explanation...")
        _tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
        _model     = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
        _model.eval()
        _model.to(DEVICE)


def get_gradient_explanation(text: str, num_features: int = 10):
    """
    Uses input * gradient (Integrated Gradients approximation)
    to find which words most influenced the prediction.
    Works natively with RoBERTa — no SHAP needed.
    """
    _load_roberta()

    inputs = _tokenizer(
        text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding=True
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    # Get embeddings with gradient tracking
    embeddings = _model.roberta.embeddings(inputs["input_ids"])
    embeddings.retain_grad()

    # Forward pass
    outputs = _model(
        inputs_embeds=embeddings,
        attention_mask=inputs["attention_mask"]
    )

    # Backprop on fake class (index 1)
    _model.zero_grad()
    fake_score = outputs.logits[0][1]
    fake_score.backward()

    # Gradient * input — importance score per token
    gradients  = embeddings.grad[0]                        # (seq, hidden)
    importance = (gradients * embeddings[0]).sum(dim=-1)   # (seq,)
    importance = importance.detach().cpu().numpy()

    # Map back to tokens
    token_ids = inputs["input_ids"].squeeze().tolist()
    tokens    = _tokenizer.convert_ids_to_tokens(token_ids)

    word_scores = []
    for token, score in zip(tokens, importance):
        if token in ["<s>", "</s>", "<pad>"]:
            continue
        clean = token.replace("Ġ", " ").replace("▁", " ").strip()
        if clean:
            word_scores.append({
                "word":      clean,
                "impact":    round(float(score), 4),
                "direction": "fake" if score > 0 else "real"
            })

    # Sort by absolute impact, return top N
    word_scores.sort(key=lambda x: abs(x["impact"]), reverse=True)
    return word_scores[:num_features]


# =============================================================
# KEYWORD SUSPICION SCORING
# Rule-based layer on top of model predictions
# =============================================================
SUSPICIOUS_KEYWORDS = {
    "high": [
        "shocking", "bombshell", "explosive", "breaking", "secret",
        "exposed", "conspiracy", "hoax", "coverup", "banned",
        "they don't want", "mainstream media", "wake up", "sheeple",
        "globalist", "deep state", "miracle", "cure", "urgent"
    ],
    "medium": [
        "anonymous", "sources say", "reportedly", "allegedly",
        "insiders", "rumored", "unconfirmed", "leaked", "whistleblower",
        "could", "might", "possible", "perhaps", "some say"
    ],
    "credible": [
        "according to", "study", "research", "published", "confirmed",
        "official", "statement", "percent", "data", "evidence",
        "university", "institute", "government", "report", "statistics"
    ]
}

def get_keyword_scores(text: str):
    text_lower = text.lower()
    found = {"high": [], "medium": [], "credible": []}

    for level, keywords in SUSPICIOUS_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                found[level].append(kw)

    return found
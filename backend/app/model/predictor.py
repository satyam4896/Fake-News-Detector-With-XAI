import torch
import joblib
import os
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from backend.app.preprocessing.cleaner import clean_text

ROBERTA_PATH  = "backend/saved_models/roberta_combined"
BASELINE_PATH = "backend/saved_models/baseline_lr.pkl"
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================
# ROBERTA PREDICTOR — main model
# =============================================================
class RobertaPredictor:
    def __init__(self):
        print(f"Loading RoBERTa predictor from {ROBERTA_PATH}...")
        self.tokenizer = RobertaTokenizer.from_pretrained(ROBERTA_PATH)
        self.model     = RobertaForSequenceClassification.from_pretrained(
            ROBERTA_PATH,
            output_attentions=True
        )
        self.model.eval()
        self.model.to(DEVICE)
        print(f"RoBERTa loaded on {DEVICE}")

    def predict(self, text: str):
        cleaned = clean_text(text)

        inputs = self.tokenizer(
            cleaned,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs      = torch.softmax(outputs.logits, dim=1).squeeze().tolist()
        pred_label = int(torch.argmax(outputs.logits, dim=1))

        # Confidence bucketing
        fake_prob = probs[1] * 100
        if fake_prob >= 75:
            verdict = "LIKELY FAKE"
        elif fake_prob >= 45:
            verdict = "POSSIBLY MISLEADING"
        else:
            verdict = "LIKELY REAL"

        return {
            "label":      "FAKE" if pred_label == 1 else "REAL",
            "verdict":    verdict,
            "fake_prob":  round(fake_prob, 1),
            "real_prob":  round(probs[0] * 100, 1),
            "confidence": round(max(probs) * 100, 1)
        }


# =============================================================
# BASELINE PREDICTOR — fallback / comparison
# =============================================================
class BaselinePredictor:
    def __init__(self):
        if os.path.exists(BASELINE_PATH):
            print("Loading baseline predictor...")
            self.pipeline = joblib.load(BASELINE_PATH)
            self.loaded   = True
        else:
            print("Baseline model not found — skipping.")
            self.loaded = False

    def predict(self, text: str):
        if not self.loaded:
            return None

        cleaned = clean_text(text)
        probs   = self.pipeline.predict_proba([cleaned])[0]
        label   = int(self.pipeline.predict([cleaned])[0])

        return {
            "label":     "FAKE" if label == 1 else "REAL",
            "verdict":   "LIKELY FAKE" if probs[1] >= .75 else ("POSSIBLY MISLEADING" if probs[1] >= .45 else "LIKELY REAL"),
            "fake_prob": round(probs[1] * 100, 1),
            "real_prob": round(probs[0] * 100, 1),
            "confidence": round(max(probs) * 100, 1)
        }
import torch
import numpy as np
from transformers import RobertaTokenizer, RobertaForSequenceClassification

MODEL_PATH = "backend/saved_models/roberta_combined"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load once globally — avoid reloading on every request
print("Loading RoBERTa for attention visualization...")
_tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
_model     = RobertaForSequenceClassification.from_pretrained(
    MODEL_PATH, output_attentions=True
)
_model.eval()
_model.to(DEVICE)


def get_attention_scores(text: str):
    inputs = _tokenizer(
        text,
        return_tensors="pt",
        max_length=128,
        truncation=True,
        padding=True
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = _model(**inputs)

    # --- Prediction ---
    probs      = torch.softmax(outputs.logits, dim=1).squeeze().tolist()
    pred_label = int(torch.argmax(outputs.logits, dim=1))

    # --- Attention extraction ---
    # outputs.attentions → tuple of (batch, heads, seq, seq) per layer
    # Use last layer, average across all heads
    last_layer    = outputs.attentions[-1].squeeze(0)  # (heads, seq, seq)
    avg_attention = last_layer.mean(dim=0)              # (seq, seq)
    cls_attention = avg_attention[0].cpu().numpy()      # (seq,) — CLS row

    # --- Token mapping ---
    token_ids = inputs["input_ids"].squeeze().tolist()
    tokens    = _tokenizer.convert_ids_to_tokens(token_ids)

    # RoBERTa uses Ġ prefix for word-start tokens
    token_scores = []
    for token, score in zip(tokens, cls_attention):
        if token in ["<s>", "</s>", "<pad>"]:
            continue
        clean_token = token.replace("Ġ", " ").replace("▁", " ").strip()
        if clean_token:
            token_scores.append({
                "token": clean_token,
                "score": float(score)
            })

    # --- Normalize scores 0–1 ---
    scores = np.array([t["score"] for t in token_scores])
    if scores.max() > scores.min():
        normalized = (scores - scores.min()) / (scores.max() - scores.min())
    else:
        normalized = np.zeros_like(scores)

    for i, t in enumerate(token_scores):
        t["normalized_score"] = float(normalized[i])

    return {
        "tokens":        token_scores,
        "prediction":    pred_label,
        "probabilities": {
            "real": round(probs[0], 4),
            "fake": round(probs[1], 4)
        },
        "label": "FAKE" if pred_label == 1 else "REAL"
    }
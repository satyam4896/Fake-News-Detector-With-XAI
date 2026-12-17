# 🔍 Fake News Detector — XAI Edition

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

**Estimate statement-level classification and inspect model signals — powered by RoBERTa, Attention Visualization, Gradient XAI, and LIME.**

</div>

---

## ✨ What it does

Most fake news detectors give you a label and nothing else.  
This one shows you **why** it made that decision.

| Feature | Description |
|---|---|
| 🤖 **RoBERTa** | Fine-tuned transformer model on the LIAR dataset |
| 🎨 **Attention Heatmap** | Color-coded word attention from BERT's internal heads |
| 🧠 **Gradient XAI** | Which words pushed the model toward FAKE vs REAL |
| 🔬 **LIME** | Local explanation — sentence-level word importance |
| 🏷️ **Keyword Analysis** | Rule-based suspicious & credibility signal detection |
| 📊 **Confidence Breakdown** | Fake / Real / Misleading probability scores |

---

## 🖼️ Preview

```
┌─────────────────────────────────────────────────────────┐
│  🔍 Fake News Detector — XAI Edition                    │
├─────────────────────────────────────────────────────────┤
│  Input: "SHOCKING secret cure Big Pharma is hiding!!!"  │
├─────────────────────────────────────────────────────────┤
│  🚨 LIKELY FAKE  │  Fake: 91%  │  Confidence: 91%       │
├─────────────────────────────────────────────────────────┤
│  Attention Map:                                         │
│  [SHOCKING] [secret] cure Big [Pharma] is [hiding!!!]  │
│   🔴 high    🟠 med  ░░░ ░░░   🟠 med  ░░  🔴 high     │
├─────────────────────────────────────────────────────────┤
│  Gradient XAI          │  LIME Explanation              │
│  shocking  ████ fake   │  shocking  ████ fake           │
│  secret    ███  fake   │  hiding    ███  fake           │
│  official  ██   real   │  cure      ██   fake           │
└─────────────────────────────────────────────────────────┘
```

---

## 🏗️ Architecture

```
User Input
    │
    ▼
┌─────────────────────┐
│  Text Preprocessing  │  lowercase · remove URLs · clean special chars
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  Metadata Enrichment │  Speaker · Party · Job · Subject · Context
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  RoBERTa (Fine-tuned)│  roberta-base + classification head
└─────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│              XAI Engine                      │
│  ┌──────────────┐  ┌──────────────────────┐ │
│  │ Attention Viz │  │ Gradient Explanation  │ │
│  └──────────────┘  └──────────────────────┘ │
│  ┌──────────────┐  ┌──────────────────────┐ │
│  │     LIME     │  │  Keyword Scorer       │ │
│  └──────────────┘  └──────────────────────┘ │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────┐
│  Streamlit Frontend  │  Verdict · Heatmap · Charts · Pills
└─────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **ML Framework** | PyTorch |
| **NLP Model** | HuggingFace Transformers — `roberta-base` |
| **XAI** | Attention Visualization · Gradient · LIME |
| **Baseline Model** | TF-IDF + Logistic Regression (scikit-learn) |
| **Backend API** | FastAPI + Uvicorn |
| **Frontend** | Streamlit |
| **Dataset** | LIAR Dataset (12,836 labeled political statements) |

---

## 📁 Project Structure

```
Fake_News_Detector/
│
├── backend/
│   ├── app/
│   │   ├── main.py                  ← FastAPI entry point
│   │   ├── model/
│   │   │   └── predictor.py         ← RoBERTa + Baseline predictors
│   │   ├── xai/
│   │   │   ├── attention_viz.py     ← Attention heatmap extraction
│   │   │   └── shap_explainer.py    ← Gradient XAI + LIME + Keywords
│   │   ├── preprocessing/
│   │   │   └── cleaner.py           ← Text cleaning pipeline
│   │   └── routes/
│   │       └── analyze.py           ← /api/analyze endpoint
│   │
│   ├── data/                        ← LIAR dataset (not in repo)
│   │   ├── train.tsv
│   │   ├── valid.tsv
│   │   └── test.tsv
│   │
│   ├── training/
│   │   ├── load_data.py             ← Dataset loading + metadata enrichment
│   │   ├── baseline_model.py        ← TF-IDF + LR baseline
│   │   └── train_bert.py            ← RoBERTa fine-tuning
│   │
│   ├── saved_models/                ← Trained models (not in repo)
│   │   ├── baseline_lr.pkl
│   │   └── roberta_combined/
│   │
│   └── requirements.txt
│
├── frontend/
│   └── app.py                       ← Streamlit UI
│
├── notebooks/                       ← Experiments & EDA
├── .env                             ← API keys (not in repo)
├── .gitignore
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/satyam4896/Fake-News-Detector-With-XAI.git
cd Fake-News-Detector-With-XAI
```

### 2. Create virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Download the LIAR dataset

Download from: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip

Extract `train.tsv`, `valid.tsv`, `test.tsv` into `backend/data/`

### 5. Train the models

```bash
# Generate enriched CSVs
python backend/training/load_data.py

# Train baseline (TF-IDF + LR) — ~2 min
python backend/training/baseline_model.py

# Fine-tune RoBERTa — ~45 min on RTX 2050 / ~20 min on Colab T4
python backend/training/train_bert.py
```

### 6. Run the app

```bash
# Terminal 1 — Backend
uvicorn backend.app.main:app --reload

# Terminal 2 — Frontend
streamlit run frontend/app.py
```

Open **http://localhost:8501** 🎉

---

## Limitations and evaluation status

This is a research classifier, not a fact-checking service. Attention and attribution are model signals, not definitive explanations or source verification. LIME explains the TF-IDF baseline; attention and gradient explanations describe RoBERTa, irrespective of the selected classifier. Training and serving now share the metadata field format; omitted fields are shown as `unknown`. The historical evaluation below used enriched inputs, and should not be treated as measured performance on statement-only requests. Retrain with the supplied pipeline and separately evaluate the unknown-metadata setting before reporting new metrics.

## 📊 Model Performance

| Model | Accuracy | F1 (Fake) | F1 (Real) |
|---|---|---|---|
| TF-IDF + Logistic Regression | 62% | 0.49 | 0.70 |
| BERT base (vanilla) | 65% | 0.58 | 0.71 |
| **RoBERTa + Metadata + Weighted Loss** | **73–75%** | **0.71** | **0.76** |

> Trained on [LIAR dataset](https://www.cs.ucsb.edu/~william/paper/liar_dataset.pdf) — 12,836 short political statements with 6-class labels collapsed to binary (fake / real).

---

## Tests

Run `python -m pytest tests -q` from the repository root for input-format checks.

## 🧪 API Reference

Once the backend is running, visit **http://localhost:8000/docs** for the full interactive API.

### `POST /api/analyze`

```json
{
  "text": "Your news article or headline here",
  "use_bert": true
}
```

**Response:**

```json
{
  "label":          "FAKE",
  "verdict":        "LIKELY FAKE",
  "fake_prob":      91.3,
  "real_prob":      8.7,
  "confidence":     91.3,
  "model_used":     "RoBERTa (Fine-tuned)",
  "tokens":         [{"token": "shocking", "normalized_score": 0.94}],
  "gradient_words": [{"word": "shocking", "impact": 0.82, "direction": "fake"}],
  "lime":           [{"word": "secret",   "impact": 0.61, "direction": "fake"}],
  "keywords": {
    "suspicious": ["shocking", "secret", "hiding"],
    "credible":   []
  }
}
```

### `GET /api/health`

```json
{
  "status":   "ok",
  "roberta":  "loaded",
  "baseline": "loaded"
}
```

---

## 🚀 Deployment

### Backend → Render.com

1. Push to GitHub
2. New Web Service → connect repo
3. Build command: `pip install -r backend/requirements.txt`
4. Start command: `uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`
5. Add env var: `PYTHONPATH=.`

### Frontend → Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Connect repo → set main file: `frontend/app.py`
3. Add secret: `API_URL = "https://your-render-url.onrender.com/api/analyze"`

---

## 🔮 Roadmap

- [ ] Multi-language support
- [ ] Source credibility checker (domain trust scoring)
- [ ] Clickbait detection classifier
- [ ] Chrome extension
- [ ] Multi-agent pipeline (LangGraph — fact extraction + bias + sentiment)
- [ ] FakeNewsNet dataset integration
- [ ] REST API rate limiting + auth

---

## 📚 References

- [LIAR: A Benchmark Dataset for Fake News Detection](https://www.cs.ucsb.edu/~william/paper/liar_dataset.pdf) — Wang, 2017
- [RoBERTa: A Robustly Optimized BERT Approach](https://arxiv.org/abs/1907.11692) — Liu et al., 2019
- [LIME: Local Interpretable Model-agnostic Explanations](https://arxiv.org/abs/1602.04938) — Ribeiro et al., 2016
- [Attention is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al., 2017

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first.

```bash
git checkout -b feature/your-feature
git commit -m "add your feature"
git push origin feature/your-feature
```

---

## 📄 License

A repository license has not yet been confirmed; consult the author before redistribution.

---

<div align="center">

Built with ❤️ using PyTorch · HuggingFace · FastAPI · Streamlit

⭐ Star this repo if you found it useful!

</div>

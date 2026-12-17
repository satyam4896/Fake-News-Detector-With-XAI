import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.append(os.path.abspath("."))
from backend.app.preprocessing.cleaner import batch_clean

# --- Load data ---
train = pd.read_csv("backend/data/train.csv").dropna()
val   = pd.read_csv("backend/data/val.csv").dropna()
test  = pd.read_csv("backend/data/test.csv").dropna()

train["text"] = batch_clean(train["text"].tolist())
val["text"]   = batch_clean(val["text"].tolist())
test["text"]  = batch_clean(test["text"].tolist())

X_train, y_train = train["text"], train["label"]
X_val,   y_val   = val["text"],   val["label"]
X_test,  y_test  = test["text"],  test["label"]

# --- Build pipelines ---
lr_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
    ("clf",   LogisticRegression(max_iter=500, C=1.0))
])

nb_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
    ("clf",   MultinomialNB())
])

# --- Train ---
print("Training Logistic Regression...")
lr_pipeline.fit(X_train, y_train)

print("Training Naive Bayes...")
nb_pipeline.fit(X_train, y_train)

# --- Evaluate ---
os.makedirs("backend/saved_models", exist_ok=True)
for name, model in [("Logistic Regression", lr_pipeline), ("Naive Bayes", nb_pipeline)]:
    preds = model.predict(X_test)
    print(f"\n{'='*40}")
    print(f"Model: {name}")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["Real", "Fake"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Real", "Fake"],
                yticklabels=["Real", "Fake"])
    plt.title(f"Confusion Matrix — {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"backend/saved_models/{name.lower().replace(' ', '_')}_cm.png")
    plt.close()

# --- Save best model (LR) ---
os.makedirs("backend/saved_models", exist_ok=True)
joblib.dump(lr_pipeline, "backend/saved_models/baseline_lr.pkl")
print("\nBaseline model saved to backend/saved_models/baseline_lr.pkl")
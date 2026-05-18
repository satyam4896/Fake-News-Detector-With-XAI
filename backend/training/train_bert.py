import os, sys
import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
sys.path.append(os.path.abspath("."))
from backend.app.preprocessing.cleaner import batch_clean

# =============================================================
# CONFIG — all improvements combined
# =============================================================
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "roberta-base"       # #1 — RoBERTa
MAX_LEN    = 128                   # #5 — longer for enriched text
BATCH_SIZE = 8                     # safe for 4GB GPU
EPOCHS     = 5                     # #3 — more epochs
LR         = 1e-5                  # #3 — lower LR
WEIGHT_DECAY = 0.01                # #3 — regularization
WARMUP_RATIO = 0.06                # #3 — warmup
PATIENCE   = 2                     # early stopping
SAVE_PATH  = "backend/saved_models/roberta_combined"

print("=" * 60)
print("FAKE NEWS DETECTOR — Combined Training")
print("=" * 60)
print(f"Device     : {DEVICE}")
print(f"Model      : {MODEL_NAME}")
print(f"Max length : {MAX_LEN}")
print(f"Batch size : {BATCH_SIZE}")
print(f"Epochs     : {EPOCHS}")
print(f"LR         : {LR}")
print("=" * 60)

# =============================================================
# DATASET CLASS
# =============================================================
class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        print(f"  Tokenizing {len(texts)} samples...")
        self.encodings = tokenizer(
            texts,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx]
        }

# =============================================================
# LOAD DATA
# =============================================================
print("\nLoading enriched data...")
train_df = pd.read_csv("backend/data/train.csv").dropna()
val_df   = pd.read_csv("backend/data/val.csv").dropna()
test_df  = pd.read_csv("backend/data/test.csv").dropna()

print(f"Train : {len(train_df)} | Val : {len(val_df)} | Test : {len(test_df)}")
print(f"\nSample enriched text:\n{train_df['text'].iloc[0]}\n")

# Clean text
train_texts = batch_clean(train_df["text"].tolist())
val_texts   = batch_clean(val_df["text"].tolist())
test_texts  = batch_clean(test_df["text"].tolist())

# =============================================================
# TOKENIZER + DATASETS
# =============================================================
print("Loading RoBERTa tokenizer...")
tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)

print("\nBuilding datasets:")
train_dataset = NewsDataset(train_texts, train_df["label"].tolist(), tokenizer)
val_dataset   = NewsDataset(val_texts,   val_df["label"].tolist(),   tokenizer)
test_dataset  = NewsDataset(test_texts,  test_df["label"].tolist(),  tokenizer)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# =============================================================
# CLASS WEIGHTS — #4
# =============================================================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=train_df["label"].values
)
weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

print(f"\nClass weights → Real: {class_weights[0]:.3f} | Fake: {class_weights[1]:.3f}")

# =============================================================
# MODEL
# =============================================================
print(f"\nLoading {MODEL_NAME}...")
model = RobertaForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    hidden_dropout_prob=0.1,        # #3 — dropout regularization
    attention_probs_dropout_prob=0.1
)
model.to(DEVICE)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params    : {total_params:,}")
print(f"Trainable params: {trainable_params:,}")

# =============================================================
# OPTIMIZER & SCHEDULER — #3
# =============================================================
# Separate LR for classifier head vs backbone
optimizer = AdamW([
    {"params": model.roberta.parameters(),   "lr": LR},
    {"params": model.classifier.parameters(),"lr": LR * 10}  # higher LR for new head
], weight_decay=WEIGHT_DECAY)

total_steps = len(train_loader) * EPOCHS
scheduler   = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(total_steps * WARMUP_RATIO),
    num_training_steps=total_steps
)

scaler = GradScaler() if DEVICE.type == "cuda" else None
print(f"\nTotal training steps : {total_steps}")
print(f"Warmup steps         : {int(total_steps * WARMUP_RATIO)}")

# =============================================================
# TRAINING FUNCTION
# =============================================================
def train_epoch(model, loader, epoch_num):
    model.train()
    total_loss   = 0
    preds_all    = []
    labels_all   = []
    num_batches  = len(loader)

    for i, batch in enumerate(loader):
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        if scaler:
            with autocast():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss    = loss_fn(outputs.logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss    = loss_fn(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.item()

        preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
        preds_all.extend(preds)
        labels_all.extend(labels.cpu().numpy())

        # Progress bar every 50 batches
        if (i + 1) % 50 == 0 or (i + 1) == num_batches:
            pct  = (i + 1) / num_batches * 100
            acc  = accuracy_score(labels_all, preds_all)
            print(f"  [{epoch_num}] Batch {i+1:>4}/{num_batches} ({pct:5.1f}%) | "
                  f"Loss: {loss.item():.4f} | Running Acc: {acc:.4f}")

    return total_loss / num_batches, accuracy_score(labels_all, preds_all)


# =============================================================
# EVALUATION FUNCTION
# =============================================================
def evaluate(model, loader):
    model.eval()
    total_loss = 0
    preds_all  = []
    labels_all = []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            outputs    = model(input_ids=input_ids, attention_mask=attention_mask)
            loss       = loss_fn(outputs.logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            preds_all.extend(preds)
            labels_all.extend(labels.cpu().numpy())

    return total_loss / len(loader), accuracy_score(labels_all, preds_all)


# =============================================================
# TRAINING LOOP — with early stopping
# =============================================================
print(f"\nStarting training...")
print("=" * 60)

os.makedirs(SAVE_PATH, exist_ok=True)

best_val_acc     = 0
patience_counter = 0
history          = []

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print("-" * 50)

    train_loss, train_acc = train_epoch(model, train_loader, epoch+1)
    val_loss,   val_acc   = evaluate(model, val_loader)

    history.append({
        "epoch":      epoch + 1,
        "train_loss": round(train_loss, 4),
        "train_acc":  round(train_acc,  4),
        "val_loss":   round(val_loss,   4),
        "val_acc":    round(val_acc,    4)
    })

    print(f"\n  Train → Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
    print(f"  Val   → Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc     = val_acc
        patience_counter = 0
        model.save_pretrained(SAVE_PATH)
        tokenizer.save_pretrained(SAVE_PATH)
        print(f"  ✓ Best model saved → val_acc={val_acc:.4f}")
    else:
        patience_counter += 1
        print(f"  ✗ No improvement ({patience_counter}/{PATIENCE})")
        if patience_counter >= PATIENCE:
            print("\n  Early stopping triggered.")
            break

# =============================================================
# TRAINING HISTORY
# =============================================================
print("\n" + "=" * 60)
print("Training History:")
hist_df = pd.DataFrame(history)
print(hist_df.to_string(index=False))

# Plot training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss", marker="o")
ax1.plot(hist_df["epoch"], hist_df["val_loss"],   label="Val Loss",   marker="o")
ax1.set_title("Loss Curve")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(hist_df["epoch"], hist_df["train_acc"], label="Train Acc", marker="o")
ax2.plot(hist_df["epoch"], hist_df["val_acc"],   label="Val Acc",   marker="o")
ax2.set_title("Accuracy Curve")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{SAVE_PATH}/training_curves.png")
plt.close()
print(f"\nTraining curves saved to {SAVE_PATH}/training_curves.png")

# =============================================================
# FINAL TEST EVALUATION
# =============================================================
print("\nLoading best model for final test evaluation...")
best_model = RobertaForSequenceClassification.from_pretrained(SAVE_PATH)
best_model.to(DEVICE)
best_model.eval()

all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for batch in test_loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        outputs        = best_model(input_ids=input_ids, attention_mask=attention_mask)
        probs          = torch.softmax(outputs.logits, dim=1).cpu().numpy()
        preds          = np.argmax(probs, axis=1)
        all_preds.extend(preds)
        all_labels.extend(batch["labels"].numpy())
        all_probs.extend(probs[:, 1])  # fake probability

test_acc = accuracy_score(all_labels, all_preds)

print(f"\n{'='*60}")
print(f"FINAL TEST ACCURACY : {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"{'='*60}")
print("\nDetailed Classification Report:")
print(classification_report(all_labels, all_preds, target_names=["Real", "Fake"]))

# Confusion matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Real", "Fake"],
            yticklabels=["Real", "Fake"])
plt.title(f"Confusion Matrix — RoBERTa Combined\nTest Acc: {test_acc:.4f}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"{SAVE_PATH}/confusion_matrix.png")
plt.close()
print(f"\nConfusion matrix saved to {SAVE_PATH}/confusion_matrix.png")
print(f"\nAll outputs saved to: {SAVE_PATH}/")
import pandas as pd
import os

COLUMNS = [
    "id", "label", "text", "subject", "speaker",
    "job", "state", "party", "barely_true", "false",
    "half_true", "mostly_true", "pants_fire", "context"
]

FAKE_LABELS = {"false", "barely-true", "pants-fire"}

def process(df):
    df["binary_label"] = df["label"].apply(
        lambda x: 1 if str(x).lower() in FAKE_LABELS else 0
    )

    df["speaker"] = df["speaker"].fillna("unknown").str.strip()
    df["subject"] = df["subject"].fillna("unknown").str.strip()
    df["party"]   = df["party"].fillna("unknown").str.strip()
    df["job"]     = df["job"].fillna("unknown").str.strip()
    df["context"] = df["context"].fillna("unknown").str.strip()
    df["text"]    = df["text"].fillna("").str.strip()

    df["enriched_text"] = (
        "Speaker: "   + df["speaker"] + ". " +
        "Party: "     + df["party"]   + ". " +
        "Job: "       + df["job"]     + ". " +
        "Subject: "   + df["subject"] + ". " +
        "Context: "   + df["context"] + ". " +
        "Statement: " + df["text"]
    )

    return df[["enriched_text", "binary_label"]].rename(
        columns={"enriched_text": "text", "binary_label": "label"}
    ).dropna()


def load_liar():
    os.makedirs("backend/data", exist_ok=True)

    print("Loading TSV files...")
    train = pd.read_csv("backend/data/train.tsv", sep="\t", header=None, names=COLUMNS)
    val   = pd.read_csv("backend/data/valid.tsv", sep="\t", header=None, names=COLUMNS)
    test  = pd.read_csv("backend/data/test.tsv",  sep="\t", header=None, names=COLUMNS)

    print("Processing and enriching with metadata...")
    train = process(train)
    val   = process(val)
    test  = process(test)

    train.to_csv("backend/data/train.csv", index=False)
    val.to_csv("backend/data/val.csv",     index=False)
    test.to_csv("backend/data/test.csv",   index=False)

    print(f"\nSaved enriched CSVs:")
    print(f"  Train : {len(train)} samples")
    print(f"  Val   : {len(val)} samples")
    print(f"  Test  : {len(test)} samples")
    print(f"\nLabel distribution (Train):")
    print(train["label"].value_counts())
    print(f"\nSample enriched text:")
    print(train["text"].iloc[0])

    return train, val, test


if __name__ == "__main__":
    load_liar()
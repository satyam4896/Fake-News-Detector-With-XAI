import re
import string

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove special characters and digits
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def batch_clean(texts: list) -> list:
    return [clean_text(t) for t in texts]


if __name__ == "__main__":
    samples = [
        "SHOCKING!!! Scientists EXPOSE Big Pharma's SECRET cure!! Visit http://scam.com",
        "The Federal Reserve raised rates by 0.25% on Wednesday, officials confirmed."
    ]
    for s in samples:
        print(f"Original : {s}")
        print(f"Cleaned  : {clean_text(s)}\n")
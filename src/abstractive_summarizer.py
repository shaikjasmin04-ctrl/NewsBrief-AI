
import pandas as pd
from transformers import pipeline

print("Loading abstractive summarization model...")

summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6"
)

def abstractive_summary(article, max_length=100, min_length=30):
    """Generate a new summary using a pretrained NLP model."""

    article = str(article).strip()

    if not article:
        return "No article provided."

    result = summarizer(
        article[:12000],
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
        truncation=True
    )
    return result[0]["summary_text"]

if __name__ == "__main__":
    df = pd.read_csv("news_sample.csv")
    article = df["article"].iloc[0]
    print("\n========== ORIGINAL ARTICLE ==========")
    print(article[:1000])
    print("\n========== ABSTRACTIVE SUMMARY ==========")
    print(abstractive_summary(article))
    print("\nAbstractive summarization completed!")

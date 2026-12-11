
import pandas as pd

from src.extractive_summarizer import extractive_summary
from src.abstractive_summarizer import abstractive_summary


def hybrid_summary(article, number_of_sentences=5):
    """Combine extractive and abstractive summarization."""

    # Step 1: Select important sentences
    extracted_text = extractive_summary(
        article,
        number_of_sentences=number_of_sentences
    )
    # Step 2: Rewrite the selected text as a concise summary
    final_summary = abstractive_summary(
        extracted_text,
        max_length=100,
        min_length=20
    )

    return final_summary

if __name__ == "__main__":
    df = pd.read_csv("news_sample.csv")
    article = df["article"].iloc[0]
    print("\n========== ORIGINAL ARTICLE ==========")
    print(article[:1000])
    print("\n========== HYBRID SUMMARY ==========")
    print(hybrid_summary(article))
    print("\nHybrid summarization completed!")

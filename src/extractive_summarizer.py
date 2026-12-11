
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extractive_summary(article, number_of_sentences=3):
    """Select important sentences from a news article."""

    sentences = re.split(r'(?<=[.!?])\s+', str(article).strip())

    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.split()) >= 5
    ]
    if not sentences:
        return "No suitable sentences found."

    if len(sentences) <= number_of_sentences:
        return " ".join(sentences)

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(sentences)

    document_vector = tfidf_matrix.mean(axis=0)
    document_vector = document_vector.A

    scores = cosine_similarity(
        tfidf_matrix,
        document_vector
    ).flatten()

    top_indices = scores.argsort()[-number_of_sentences:]
    top_indices = sorted(top_indices)

    return " ".join(sentences[i] for i in top_indices)

if __name__ == "__main__":
    df = pd.read_csv("news_sample.csv")
    article = df["article"].iloc[0]

    print("\n========== ORIGINAL ARTICLE ==========")
    print(article[:1000])

    print("\n========== EXTRACTIVE SUMMARY ==========")
    print(extractive_summary(article, number_of_sentences=3))

    print("\nExtractive summarization completed successfully!")


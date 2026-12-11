
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing1 import preprocess_text
def calculate_similarity(articles):
    """Calculate similarity scores between news articles."""

    processed_articles = [
        preprocess_text(article)
        for article in articles
    ]
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(processed_articles)
    similarity_matrix = cosine_similarity(tfidf_matrix)
    return similarity_matrix
if __name__ == "__main__":
    df = pd.read_csv("news_sample.csv")

    # Use five articles for this initial test
    articles = df["article"].iloc[:5].fillna("").tolist()
    similarity = calculate_similarity(articles)
    print("\n========== ARTICLE SIMILARITY ==========")

    for i in range(len(articles)):
        for j in range(i + 1, len(articles)):
            print(
                f"Article {i + 1} vs Article {j + 1}: "
                f"{similarity[i][j]:.3f}"
            )

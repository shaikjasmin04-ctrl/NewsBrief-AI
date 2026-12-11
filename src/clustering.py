
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from src.preprocessing1 import preprocess_text

def cluster_news(articles, number_of_clusters=5):
    """Group news articles using TF-IDF and K-Means."""
    processed_articles = [
        preprocess_text(article)
        for article in articles
    ]
    vectorizer = TfidfVectorizer(
        max_features=5000,
        min_df=1
    )
    tfidf_matrix = vectorizer.fit_transform(processed_articles)

    model = KMeans(
        n_clusters=min(number_of_clusters, len(articles)),
        random_state=42,
        n_init=10
    )
    cluster_labels = model.fit_predict(tfidf_matrix)

    return cluster_labels
if __name__ == "__main__":
    df = pd.read_csv("news_sample.csv")

    # Use 20 articles for the first clustering test
    articles = df["article"].fillna("").iloc[:20].tolist()
    labels = cluster_news(articles, number_of_clusters=5)

    results = pd.DataFrame({
        "Article_Number": range(1, len(articles) + 1),
        "Cluster": labels,
        "Article_Preview": [
            article[:120].replace("\n", " ")
            for article in articles
        ]
    })
    print("\n========== NEWS EVENT CLUSTERS ==========")

    for cluster_id in sorted(results["Cluster"].unique()):
        print(f"\n--- Cluster {cluster_id + 1} ---")

        group = results[results["Cluster"] == cluster_id]

        for _, row in group.iterrows():
            print(
                f"Article {row['Article_Number']}: "
                f"{row['Article_Preview']}..."
            )
    results.to_csv("clustered_news.csv", index=False)

    print("\nResults saved to clustered_news.csv")


import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

from src.preprocessing1 import preprocess_text


def discover_topics(articles, number_of_topics=5, words_per_topic=8):
    """Discover common topics across news articles using LDA."""

    processed_articles = [
        preprocess_text(article)
        for article in articles
    ]

    vectorizer = CountVectorizer(
        max_features=5000,
        min_df=1
    )

    document_term_matrix = vectorizer.fit_transform(
        processed_articles
    )

    lda = LatentDirichletAllocation(
        n_components=min(number_of_topics, len(articles)),
        random_state=42,
        max_iter=10
    )

    lda.fit(document_term_matrix)

    feature_names = vectorizer.get_feature_names_out()
    topics = {}

    for topic_index, topic_weights in enumerate(lda.components_):
        top_indices = topic_weights.argsort()[-words_per_topic:][::-1]

        topics[f"Topic {topic_index + 1}"] = [
            feature_names[index] for index in top_indices
        ]

    return topics


if __name__ == "__main__":
    df = pd.read_csv("news_sample.csv")

    articles = df["article"].fillna("").iloc[:100].tolist()

    topics = discover_topics(articles, number_of_topics=5)

    print("\n========== DISCOVERED NEWS TOPICS ==========")

    for topic, words in topics.items():
        print(f"\n{topic}:")
        print(", ".join(words))

    print("\nTopic modeling completed successfully!")

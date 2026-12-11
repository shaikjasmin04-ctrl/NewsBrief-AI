
import pandas as pd

from src.preprocessing1 import (
    clean_text,
    preprocess_text,
    extract_entities
)

# Load the news dataset
df = pd.read_csv("news_sample.csv")
# Select the first news article
article = df["article"].iloc[0]
# 1. Display original article
print("\n========== ORIGINAL ARTICLE ==========")
print(article[:500])
# 2. Clean the article
cleaned_text = clean_text(article)
print("\n========== CLEANED TEXT ==========")
print(cleaned_text[:500])
# 3. Preprocess the article
processed_text = preprocess_text(article)
print("\n========== PREPROCESSED TEXT ==========")
print(processed_text[:500])
# 4. Extract named entities
entities = extract_entities(article)
print("\n========== NAMED ENTITIES ==========")

for entity in entities:
    print(entity["text"], "->", entity["label"])
print("\nPreprocessing test completed successfully!")

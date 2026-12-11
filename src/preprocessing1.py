

import re
import nltk
import spacy

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# Load English NLP model
nlp = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words("english"))

# Common news-reporting words
news_stop_words = {
    "said", "say", "says", "told", "according",
    "report", "reported", "reportedly", "reuters",
    "cnn", "would", "could", "also", "one", "two"
}

stop_words.update(news_stop_words)
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """Remove HTML tags, URLs, and extra spaces."""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_text(text):
    """Tokenize, remove stopwords, and lemmatize."""
    text = clean_text(text).lower()
    tokens = word_tokenize(text)

    processed_tokens = []

    for token in tokens:
        if token.isalpha() and token not in stop_words:
            lemma = lemmatizer.lemmatize(token)
            processed_tokens.append(lemma)

    return " ".join(processed_tokens)


def extract_entities(text):
    """Extract named entities using spaCy."""
    doc = nlp(clean_text(text))

    entities = []

    for ent in doc.ents:
        entities.append({
            "text": ent.text,
            "label": ent.label_
        })

    return entities

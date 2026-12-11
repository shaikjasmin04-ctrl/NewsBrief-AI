import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# -----------------------------
# 1. Website configuration
# -----------------------------
st.set_page_config(
    page_title="NewsBrief AI",
    page_icon="📰",
    layout="wide"
)

st.title("📰 NewsBrief AI")
st.subheader("Multi-Document Summarization for News Events")

st.write(
    "Explore news articles about the same event and generate "
    "a combined summary from multiple documents."
)

# -----------------------------
# 2. Sample news dataset
# These are demonstration articles,
# not real news reports.
# -----------------------------
news_data = [
    {
        "title": "Heavy Rain Causes City Flooding",
        "event": "City Flood",
        "source": "Demo Source 1",
        "article": (
            "Heavy rainfall caused flooding in several parts of the city. "
            "Local authorities advised residents to avoid flooded roads. "
            "Emergency teams were deployed to help affected families."
        )
    },
    {
        "title": "Rescue Teams Help Flood Victims",
        "event": "City Flood",
        "source": "Demo Source 2",
        "article": (
            "Rescue teams helped residents in areas affected by heavy rain. "
            "Several roads remained underwater. Authorities opened temporary "
            "shelters and asked people to follow official safety instructions."
        )
    },
    {
        "title": "Space Agency Announces New Mission",
        "event": "Space Mission",
        "source": "Demo Source 3",
        "article": (
            "The national space agency announced plans for a new space mission. "
            "Scientists will study the mission objectives and prepare the required "
            "instruments. The launch schedule will depend on technical testing."
        )
    },
    {
        "title": "Scientists Prepare Spacecraft Instruments",
        "event": "Space Mission",
        "source": "Demo Source 4",
        "article": (
            "Engineers are testing instruments for an upcoming space mission. "
            "The team is checking spacecraft systems before launch. Scientists "
            "expect the mission to provide useful research data."
        )
    },
    {
        "title": "Electric Vehicle Sales Increase",
        "event": "Electric Vehicles",
        "source": "Demo Source 5",
        "article": (
            "Electric vehicle sales increased as more customers considered "
            "alternative transportation. Manufacturers are expanding their "
            "electric vehicle offerings. Charging infrastructure remains "
            "an important consideration for buyers."
        )
    },
    {
        "title": "New Electric Vehicle Charging Stations Planned",
        "event": "Electric Vehicles",
        "source": "Demo Source 6",
        "article": (
            "Plans were announced to expand electric vehicle charging stations. "
            "The additional stations aim to make charging more convenient. "
            "Industry experts say charging access can influence electric "
            "vehicle adoption."
        )
    }
]

df = pd.DataFrame(news_data)

# -----------------------------
# 3. Sidebar
# -----------------------------
st.sidebar.header("News Selection")

event_list = sorted(df["event"].unique())

selected_event = st.sidebar.selectbox(
    "Choose a news event",
    event_list
)

sentence_count = st.sidebar.slider(
    "Summary length (sentences)",
    min_value=1,
    max_value=5,
    value=3
)

# -----------------------------
# 4. Display related articles
# -----------------------------
event_articles = df[df["event"] == selected_event]

st.markdown(f"### 🗞️ {selected_event}")
st.write(f"Number of related articles: {len(event_articles)}")

for _, row in event_articles.iterrows():
    with st.expander(row["title"]):
        st.caption(f"Source: {row['source']}")
        st.write(row["article"])

# -----------------------------
# 5. Extractive summarization
# -----------------------------

def generate_summary(articles, number_of_sentences=3):
    full_text = " ".join(articles)

    sentences = re.split(r"(?<=[.!?])\s+", full_text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return "No text is available to summarize."

    if len(sentences) <= number_of_sentences:
        return " ".join(sentences)

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        sentence_vectors = vectorizer.fit_transform(sentences)

        document_vector = np.asarray(
            sentence_vectors.mean(axis=0)
        ).reshape(1, -1)

        scores = cosine_similarity(
            sentence_vectors,
            document_vector
        ).ravel()

        selected_indices = sorted(
            scores.argsort()[-number_of_sentences:]
        )

        summary = [sentences[i] for i in selected_indices]
        return " ".join(summary)

    except ValueError:
        return " ".join(sentences[:number_of_sentences])
# -----------------------------
# 6. Generate summary
# -----------------------------
st.markdown("---")
st.markdown("### ✨ Generate Combined Summary")

if st.button("Generate Summary", type="primary"):
    articles = event_articles["article"].tolist()

    summary = generate_summary(
        articles,
        sentence_count
    )

    st.success("Summary generated!")
    st.write(summary)

    st.download_button(
        label="Download Summary",
        data=summary,
        file_name="news_summary.txt",
        mime="text/plain"
    )

# -----------------------------
# 7. Dataset preview
# -----------------------------
with st.expander("View dataset table"):
    st.dataframe(df, width="stretch")

st.caption(
    "Prototype version: uses illustrative sample articles and "
    "TF-IDF-based extractive summarization."
)

import os
import re
import streamlit as st
import pandas as pd
import numpy as np
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Download NLTK data
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Preprocessing - same as the notebook
STOP = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
lemma_cache = {}

def lemma(word):
    if word not in lemma_cache:
        word = lemmatizer.lemmatize(word, "v")
        lemma_cache[word] = lemmatizer.lemmatize(word, "n")
    return lemma_cache[word]

def preprocess(text):
    text = text.lower()
    words = re.findall(r"[a-z0-9]+", text)
    words = [w for w in words if w not in STOP and len(w) > 1]
    return [lemma(w) for w in words]

# Page settings
st.set_page_config(
    page_title="MedSearch",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 MedSearch")
st.subheader("Medical Information Retrieval System")
st.write("Search for medical information using your preferred method.")

# Load data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(BASE_DIR, "data", "pages.csv"))
df = df.dropna(subset=["title", "text"]).reset_index(drop=True)

# Build TF-IDF index
docs_text = (df["title"] + " ") * 3 + df["text"]

vectorizer = TfidfVectorizer(
    analyzer=preprocess,
    sublinear_tf=True
)

tfidf_matrix = vectorizer.fit_transform(docs_text)

# Load embeddings
doc_embeddings = np.load(
    os.path.join(BASE_DIR, "index", "doc_embeddings.npy")
)

model = SentenceTransformer("all-MiniLM-L6-v2")

# Search functions
def tfidf_search(query, k=5):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).ravel()
    order = scores.argsort()[::-1][:k]
    return [(int(i), float(scores[i])) for i in order]

def semantic_search(query, k=5):
    query_emb = model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = doc_embeddings @ query_emb
    order = scores.argsort()[::-1][:k]

    return [(int(i), float(scores[i])) for i in order]

def scale(scores):
    minimum = scores.min()
    maximum = scores.max()

    if maximum == minimum:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)

def hybrid_search(query, k=5, alpha=0.5):
    query_vec = vectorizer.transform([query])
    tfidf_scores = cosine_similarity(
        query_vec, tfidf_matrix
    ).ravel()

    query_emb = model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    semantic_scores = doc_embeddings @ query_emb

    combined = (
        alpha * scale(tfidf_scores)
        + (1 - alpha) * scale(semantic_scores)
    )

    order = combined.argsort()[::-1][:k]

    return [(int(i), float(combined[i])) for i in order]

# Search interface
if "method" not in st.session_state:
    st.session_state.method = "hybrid"

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Keyword Search", use_container_width=True):
        st.session_state.method = "keyword"

with col2:
    if st.button("Semantic Search", use_container_width=True):
        st.session_state.method = "semantic"

with col3:
    if st.button("Hybrid Search", use_container_width=True):
        st.session_state.method = "hybrid"

st.info("Selected method: " + st.session_state.method.title())

query = st.text_input("Enter your medical query:")

if st.button("Search", type="primary"):

    if not query.strip():
        st.warning("Please enter a search query.")

    else:
        check_results = tfidf_search(query, k=1)

        if check_results[0][1] < 0.05:
            st.warning(
                "This search is outside the medical domain "
                "or no relevant results were found."
            )

        else:
            if st.session_state.method == "keyword":
                results = tfidf_search(query)

            elif st.session_state.method == "semantic":
                results = semantic_search(query)

            else:
                results = hybrid_search(query)

            st.subheader("Search Results")

            for doc_id, score in results:
                st.markdown("---")
                st.markdown("### " + str(df.iloc[doc_id]["title"]))
                st.write(str(df.iloc[doc_id]["text"])[:300] + "...")
                st.write("Score:", round(score, 3))
                st.markdown(
                    "[Read More](" + str(df.iloc[doc_id]["url"]) + ")"
                )

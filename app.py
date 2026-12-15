
import os
import re
import streamlit as st
import pandas as pd
import numpy as np
import nltk
import chromadb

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
    page_title="MedSearch | Medical Search Engine",
    page_icon="🩺",
    layout="wide"
)

# Medical Theme
st.markdown("""
<style>

.stApp {
    background-color: #f3f8fb;
}

header {
    background-color: transparent;
}

.main-title {
    background: linear-gradient(120deg, #087f8c, #36a6b5);
    padding: 30px;
    border-radius: 18px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

.main-title h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 8px;
}

.main-title p {
    color: #eafcff;
    font-size: 17px;
}

.section-title {
    color: #087f8c;
    font-size: 23px;
    font-weight: bold;
    margin-top: 20px;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid #b5dce0;
    color: #087f8c;
    background-color: white;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #e1f3f5;
    border-color: #087f8c;
    color: #087f8c;
}

div.stButton > button[kind="primary"] {
    background-color: #087f8c;
    color: white;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #066b76;
    color: white;
}

div[data-testid="stTextInput"] input {
    border-radius: 10px;
    border: 1px solid #b5dce0;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-title">
    <h1>🩺 MedSearch</h1>
    <p>Your Medical Information Search Engine</p>
    <p>Explore reliable medical information with intelligent search.</p>
</div>
""", unsafe_allow_html=True)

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

# Create ChromaDB collection
@st.cache_resource
def get_chroma_collection():

    client = chromadb.Client()

    collection = client.get_or_create_collection(
        name="medsearch_documents",
        metadata={"hnsw:space": "cosine"}
    )

    if collection.count() == 0:

        if len(doc_embeddings) != len(df):
            raise ValueError("Documents and embeddings do not match.")

        collection.add(
            ids=[str(i) for i in range(len(df))],
            embeddings=doc_embeddings.astype(float).tolist(),
            metadatas=[
                {
                    "title": str(df.loc[i, "title"]),
                    "url": str(df.loc[i, "url"])
                }
                for i in range(len(df))
            ]
        )

    return collection


collection = get_chroma_collection()

# Search functions
def tfidf_search(query, k=5):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).ravel()
    order = scores.argsort()[::-1][:k]
    return [(int(i), float(scores[i])) for i in order]

def semantic_search(query, k=10):

    query_emb = model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    results = collection.query(
        query_embeddings=[query_emb.tolist()],
        n_results=min(k, collection.count())
    )

    output = []

    for doc_id, distance in zip(
        results["ids"][0],
        results["distances"][0]
    ):
        score = 1 - distance
        output.append((int(doc_id), float(score)))

    return output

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

            # Page settings
st.set_page_config(
    page_title="MedSearch | Medical Search Engine",
    page_icon="🩺",
    layout="wide"
)

# Medical Theme
st.markdown("""
<style>

.stApp {
    background-color: #f3f8fb;
}

header {
    background-color: transparent;
}

.main-title {
    background: linear-gradient(120deg, #087f8c, #36a6b5);
    padding: 30px;
    border-radius: 18px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

.main-title h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 8px;
}

.main-title p {
    color: #eafcff;
    font-size: 17px;
}

.section-title {
    color: #087f8c;
    font-size: 23px;
    font-weight: bold;
    margin-top: 20px;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid #b5dce0;
    color: #087f8c;
    background-color: white;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #e1f3f5;
    border-color: #087f8c;
    color: #087f8c;
}

div.stButton > button[kind="primary"] {
    background-color: #087f8c;
    color: white;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #066b76;
    color: white;
}

div[data-testid="stTextInput"] input {
    border-radius: 10px;
    border: 1px solid #b5dce0;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-title">
    <h1>🩺 MedSearch</h1>
    <p>Your Medical Information Search Engine</p>
    <p>Explore reliable medical information with intelligent search.</p>
</div>
""", unsafe_allow_html=True)

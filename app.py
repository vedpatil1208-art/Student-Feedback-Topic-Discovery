import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

# --- Page Configuration ---
st.set_page_config(
    page_title="Student Feedback Topic Discovery",
    page_icon="🎓",
    layout="wide"
)

# --- Domain Stopwords & Sample Data ---
DOMAIN_STOPWORDS = [
    "university", "college", "semester", "student", "students",
    "please", "need", "needs", "really", "very", "also", "get", "make"
]

SAMPLE_COMMENTS = [
    "Professor explains algorithms clearly and uses great real-world examples in lectures.",
    "The lecturer rushes through slides too fast without answering doubts during class.",
    "Teaching style in Operating Systems is engaging, though more tutorials would help.",
    "Instructors should share lecture notes before class so we can follow along better.",
    "Faculty members are approachable during office hours and clarify complex concepts.",
    "The compiler lab computers freeze frequently and lack updated Linux packages.",
    "Oscilloscopes in the electronics lab are outdated and half of the probes are broken.",
    "Lab assistants are helpful, but there are not enough working systems for everyone.",
    "Need better Wi-Fi inside the programming lab to download project dependencies.",
    "Hardware lab equipment needs calibration before practical exams begin.",
    "Hostel Wi-Fi disconnects every night after 10 PM making online submissions hard.",
    "Water coolers on the third floor of the boys hostel have not worked all week.",
    "Hostel rooms need better ventilation and regular pest control maintenance.",
    "Laundry facilities in the girls hostel are overcrowded on weekends.",
    "Hostel curfew timings are too strict for students working late on capstone projects.",
    "Canteen food quality has dropped while prices increased this semester.",
    "There are very few healthy breakfast options available in the main cafeteria.",
    "Hygiene near the canteen washbasins needs immediate attention from management.",
    "Long queues during lunch break leave barely ten minutes to eat before afternoon labs.",
    "Drinking water dispensers in the canteen often run empty by noon.",
    "Back-to-back three-hour morning lectures without a break are exhausting.",
    "Exam timetable clashes with project viva dates for third-year CSE students.",
    "Friday afternoon slots should be reserved for club activities and remedial classes.",
    "Too many gaps between morning theory classes and evening lab sessions.",
    "Timetable changes are announced too late on Sunday night before classes start.",
    "The lecturer teaches well, but the lab computers crash during every coding session.",
    "Canteen food is decent, however the hostel Wi-Fi is completely unusable at night.",
    "Morning timetable is packed tightly, and the projector in lecture hall 4 is blurry."
]

# --- Helper Functions ---
def anonymize_text(text: str) -> str:
    """Redacts emails, phone numbers, and student roll/ID patterns."""
    text = re.sub(r'\b[\w.-]+@[\w.-]+\.\w+\b', '[EMAIL_REDACTED]', text)
    text = re.sub(r'\b\d{10}\b', '[PHONE_REDACTED]', text)
    text = re.sub(r'\b(20\d{2}[A-Z]{2,4}\d{3,5}|ID[-_]?\d+)\b', '[ID_REDACTED]', text, flags=re.IGNORECASE)
    return text

def split_multi_topic_clauses(comments: list[str]) -> list[str]:
    """Splits compound feedback containing contrastive conjunctions into single-topic clauses."""
    clauses = []
    for comment in comments:
        cleaned = anonymize_text(comment.strip())
        parts = re.split(r'\b(?:but|however|though|while)\b|;', cleaned, flags=re.IGNORECASE)
        for part in parts:
            part = part.strip(" .,!")
            if len(part.split()) >= 4:
                clauses.append(part)
    return clauses

def infer_theme_name(top_terms: list[str]) -> str:
    """Maps top cluster keywords to human-readable university department themes."""
    term_str = " ".join(top_terms).lower()
    if any(k in term_str for k in ["lecture", "professor", "lecturer", "teaching", "slides", "class"]):
        return "Teaching & Pedagogy"
    if any(k in term_str for k in ["lab", "computers", "equipment", "oscilloscopes", "systems", "hardware"]):
        return "Laboratory Infrastructure"
    if any(k in term_str for k in ["hostel", "rooms", "curfew", "laundry", "water", "wi"]):
        return "Hostel & Accommodation"
    if any(k in term_str for k in ["canteen", "food", "lunch", "cafeteria", "hygiene", "breakfast"]):
        return "Canteen & Dining"
    if any(k in term_str for k in ["timetable", "slots", "exam", "morning", "gaps", "schedule"]):
        return "Timetable & Scheduling"
    return f"Theme ({', '.join(top_terms[:2]).title()})"

# --- Main App UI ---
st.title("🎓 Student Feedback Topic Discovery")
st.markdown(
    "Unsupervised **TF-IDF + K-Means Text Clustering** for discovering key administrative themes "
    "(Teaching, Labs, Hostel, Canteen, Timetable) from open-text student feedback."
)

# Sidebar Controls
st.sidebar.header("⚙️ Model & Privacy Controls")
num_clusters = st.sidebar.slider("Number of Topics (K)", min_value=2, max_value=8, value=5)
split_clauses = st.sidebar.checkbox("Split multi-topic comments", value=True, help="Separates compound sentences like 'Good teaching, but bad Wi-Fi'")
min_cluster_size = st.sidebar.number_input("Anonymity Threshold (Min comments per theme)", min_value=1, max_value=10, value=3)

st.sidebar.markdown("---")
st.sidebar.subheader("📂 Data Source")
uploaded_file = st.sidebar.file_uploader("Upload Feedback CSV (must have a 'comment' column)", type=["csv"])

# Load Data
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    if "comment" not in df_raw.columns:
        st.error("Uploaded CSV must contain a column named `comment`.")
        st.stop()
    raw_comments = df_raw["comment"].dropna().astype(str).tolist()
    st.success(f"Loaded {len(raw_comments)} comments from uploaded CSV.")
else:
    raw_comments = SAMPLE_COMMENTS
    st.info(f"Using built-in sample dataset ({len(raw_comments)} realistic university feedback comments). Upload a CSV in the sidebar to test your own data.")

# Step 1: Preprocessing & Clause Splitting
if split_clauses:
    processed_texts = split_multi_topic_clauses(raw_comments)
else:
    processed_texts = [anonymize_text(c) for c in raw_comments if len(c.split()) >= 3]

if len(processed_texts) <= num_clusters:
    st.warning("Not enough feedback items for the selected number of clusters. Reduce K or add more comments.")
    st.stop()

# Step 2: TF-IDF Vectorization (L2 Normalized)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
combined_stopwords = list(ENGLISH_STOP_WORDS.union(DOMAIN_STOPWORDS))

vectorizer = TfidfVectorizer(
    stop_words=combined_stopwords,
    ngram_range=(1, 2),
    max_df=0.85,
    min_df=1,
    norm="l2"
)
X = vectorizer.fit_transform(processed_texts)
feature_names = np.array(vectorizer.get_feature_names_out())

# Step 3: K-Means Clustering & Stability Check
kmeans_primary = KMeans(n_clusters=num_clusters, init="k-means++", n_init=10, random_state=42)
labels_primary = kmeans_primary.fit_predict(X)

kmeans_check = KMeans(n_clusters=num_clusters, init="k-means++", n_init=10, random_state=99)
labels_check = kmeans_check.fit_predict(X)

sil_score = silhouette_score(X, labels_primary, metric="cosine")
ari_score = adjusted_rand_score(labels_primary, labels_check)

# --- Evaluation Metrics Row ---
st.subheader("📊 Model Evaluation & Stability Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Raw Comments", len(raw_comments))
col2.metric("Analyzed Clauses", len(processed_texts))
col3.metric("Cosine Silhouette Score", f"{sil_score:.3f}")
col4.metric("Seed Stability (ARI)", f"{ari_score:.3f}")

# --- Departmental Summary Table ---
st.subheader("📋 Departmental Theme Summary Report")
summary_rows = []
centroids = kmeans_primary.cluster_centers_

for cluster_id in range(num_clusters):
    cluster_indices = np.where(labels_primary == cluster_id)[0]
    count = len(cluster_indices)

    # Top 5 TF-IDF keywords for the cluster centroid
    top_term_indices = centroids[cluster_id].argsort()[::-1][:5]
    top_words = feature_names[top_term_indices].tolist()
    theme_name = infer_theme_name(top_words)

    # Privacy Guardrail: Suppress sample quotes for tiny clusters
    if count < min_cluster_size:
        sample_quote = f"[Suppressed: Cluster size ({count}) below anonymity threshold ({min_cluster_size})]"
    else:
        cluster_vectors = X[cluster_indices]
        sims = cosine_similarity(cluster_vectors, centroids[cluster_id].reshape(1, -1)).ravel()
        best_idx = cluster_indices[np.argmax(sims)]
        sample_quote = f'"{processed_texts[best_idx]}"'

    summary_rows.append({
        "Theme Name": theme_name,
        "Top Words (TF-IDF)": ", ".join(top_words),
        "Comment Count": count,
        "Share (%)": round((count / len(processed_texts)) * 100, 1),
        "Representative Comment": sample_quote
    })

summary_df = pd.DataFrame(summary_rows).sort_values(by="Comment Count", ascending=False)
st.dataframe(summary_df, use_container_width=True, hide_index=True)

# --- Interactive Cluster Explorer ---
st.subheader("🔍 Inspect Individual Theme Comments")
selected_theme = st.selectbox("Select a discovered theme to view anonymized feedback:", summary_df["Theme Name"].tolist())
selected_row_idx = summary_df[summary_df["Theme Name"] == selected_theme].index[0]
cluster_items = [processed_texts[i] for i in np.where(labels_primary == selected_row_idx)[0]]

if len(cluster_items) < min_cluster_size:
    st.warning("Individual comments hidden to protect student anonymity.")
else:
    for item in cluster_items:
        st.markdown(f"- {item}")

import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================================
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# =====================================================================
st.set_page_config(
    page_title="Student Feedback Topic Discovery",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background-color: #f8f9fb;
            border: 1px solid #e6e9ef;
            padding: 1rem;
            border-radius: 0.6rem;
        }
        .theme-badge {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            font-size: 0.85rem;
            font-weight: 600;
            border-radius: 999px;
            background-color: #eef2ff;
            color: #3730a3;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# 2. CONSTANTS & BUILT-IN SAMPLE DATASET
# =====================================================================
DOMAIN_STOPWORDS = {
    "university", "college", "semester", "student", "students",
    "please", "need", "needs", "really", "very", "also", "get", "make"
}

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
    "Morning timetable is packed tightly, and the projector in lecture hall 4 is blurry.",
]

# =====================================================================
# 3. TEXT PROCESSING & ML PIPELINE FUNCTIONS
# =====================================================================
def anonymize_text(text: str) -> str:
    """Redacts emails, phone numbers, and student roll/ID patterns."""
    text = re.sub(r"\b[\w.-]+@[\w.-]+\.\w+\b", "[EMAIL_REDACTED]", text)
    text = re.sub(r"\b\d{10}\b", "[PHONE_REDACTED]", text)
    text = re.sub(
        r"\b(20\d{2}[A-Z]{2,4}\d{3,5}|ID[-_]?\d+)\b",
        "[ID_REDACTED]",
        text,
        flags=re.IGNORECASE,
    )
    return text


def prepare_corpus(comments: list[str], split_multi_topic: bool) -> list[str]:
    """Anonymizes comments and optionally splits compound multi-topic sentences."""
    processed = []
    for raw in comments:
        cleaned = anonymize_text(raw.strip())
        if split_multi_topic:
            clauses = re.split(r"\b(?:but|however|though|while)\b|;", cleaned, flags=re.IGNORECASE)
            for clause in clauses:
                clause = clause.strip(" .,!")
                if len(clause.split()) >= 4:
                    processed.append(clause)
        else:
            if len(cleaned.split()) >= 3:
                processed.append(cleaned)
    return processed


def infer_theme_label(top_terms: list[str]) -> str:
    """Maps cluster top keywords to human-interpretable administrative categories."""
    joined = " ".join(top_terms).lower()
    mapping = [
        (["lecture", "professor", "lecturer", "teaching", "slides", "class"], "Teaching & Pedagogy"),
        (["lab", "computers", "equipment", "oscilloscopes", "systems", "hardware"], "Laboratory Infrastructure"),
        (["hostel", "rooms", "curfew", "laundry", "water", "wi"], "Hostel & Accommodation"),
        (["canteen", "food", "lunch", "cafeteria", "hygiene", "breakfast"], "Canteen & Dining"),
        (["timetable", "slots", "exam", "morning", "gaps", "schedule"], "Timetable & Scheduling"),
    ]
    for keywords, label in mapping:
        if any(k in joined for k in keywords):
            return label
    return f"General Theme ({', '.join(top_terms[:2]).title()})"


@st.cache_data(show_spinner=False)
def run_topic_clustering(texts: list[str], k: int, min_cluster_size: int):
    """Vectorizes text with L2-normalized TF-IDF and clusters using K-Means++."""
    stopwords = list(ENGLISH_STOP_WORDS.union(DOMAIN_STOPWORDS))
    vectorizer = TfidfVectorizer(
        stop_words=stopwords,
        ngram_range=(1, 2),
        max_df=0.85,
        min_df=1,
        norm="l2",
    )
    X = vectorizer.fit_transform(texts)
    feature_names = np.array(vectorizer.get_feature_names_out())

    # Primary clustering & stability verification across seeds
    model_primary = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels_primary = model_primary.fit_predict(X)

    model_check = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=99)
    labels_check = model_check.fit_predict(X)

    sil_score = silhouette_score(X, labels_primary, metric="cosine")
    ari_score = adjusted_rand_score(labels_primary, labels_check)

    centroids = model_primary.cluster_centers_
    summary_records = []
    cluster_map = {}

    for cid in range(k):
        idx = np.where(labels_primary == cid)[0]
        count = len(idx)

        top_idx = centroids[cid].argsort()[::-1][:5]
        top_words = feature_names[top_idx].tolist()
        theme_name = infer_theme_label(top_words)

        # Ensure unique theme labels if two clusters map to the same category
        if theme_name in cluster_map:
            theme_name = f"{theme_name} #{cid + 1}"

        if count < min_cluster_size:
            sample_quote = f"[Suppressed: Fewer than {min_cluster_size} comments]"
            cluster_map[theme_name] = []
        else:
            sims = cosine_similarity(X[idx], centroids[cid].reshape(1, -1)).ravel()
            best_doc_idx = idx[np.argmax(sims)]
            sample_quote = texts[best_doc_idx]
            cluster_map[theme_name] = [texts[i] for i in idx]

        summary_records.append(
            {
                "Theme Name": theme_name,
                "Top Keywords": ", ".join(top_words),
                "Comments": count,
                "Share (%)": round((count / len(texts)) * 100, 1),
                "Representative Comment": sample_quote,
            }
        )

    summary_df = pd.DataFrame(summary_records).sort_values(by="Comments", ascending=False)
    return summary_df, cluster_map, sil_score, ari_score, X.shape[1]


# =====================================================================
# 4. SIDEBAR CONTROLS
# =====================================================================
with st.sidebar:
    st.header("🎛️ Configuration")

    uploaded_file = st.file_uploader(
        "Upload Student Feedback (CSV)",
        type=["csv"],
        help="CSV file must include a column named 'comment'.",
    )

    st.divider()
    st.subheader("Clustering Parameters")
    num_clusters = st.slider("Number of Themes (K)", min_value=2, max_value=8, value=5)
    split_clauses = st.toggle(
        "Split multi-topic comments",
        value=True,
        help="Splits compound feedback (e.g., 'Good teaching, but poor Wi-Fi') into separate clauses.",
    )

    st.divider()
    st.subheader("Privacy & Governance")
    min_cluster_size = st.number_input(
        "Anonymity Threshold (Min size)",
        min_value=1,
        max_value=10,
        value=3,
        help="Clusters smaller than this threshold suppress quotes to prevent student identification.",
    )

# =====================================================================
# 5. MAIN DASHBOARD LAYOUT
# =====================================================================
st.title("🎓 Student Feedback Topic Discovery")
st.caption("Unsupervised TF-IDF & K-Means Text Clustering for University Administration")

# Load & validate input data
if uploaded_file is not None:
    df_input = pd.read_csv(uploaded_file)
    if "comment" not in df_input.columns:
        st.error("Invalid CSV format: Please ensure your file has a column named `comment`.")
        st.stop()
    raw_comments = df_input["comment"].dropna().astype(str).tolist()
    data_badge = f"Uploaded Dataset ({len(raw_comments)} comments)"
else:
    raw_comments = SAMPLE_COMMENTS
    data_badge = f"Sample University Dataset ({len(raw_comments)} comments)"

processed_texts = prepare_corpus(raw_comments, split_clauses)

if len(processed_texts) <= num_clusters:
    st.warning("Not enough feedback entries for the selected number of themes. Lower K or add more feedback.")
    st.stop()

summary_df, cluster_map, sil_score, ari_score, vocab_size = run_topic_clustering(
    processed_texts, num_clusters, min_cluster_size
)

# Top KPI Cards
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Raw Submissions", len(raw_comments))
kpi2.metric("Analyzed Clauses", len(processed_texts))
kpi3.metric("Cosine Silhouette", f"{sil_score:.3f}", help="Measures cluster cohesion and separation (-1 to 1).")
kpi4.metric("Seed Stability (ARI)", f"{ari_score:.3f}", help="Agreement across different random initializations (0 to 1).")

st.markdown("")

# Organized Navigation Tabs (Keeps raw comments tucked away cleanly)
tab_overview, tab_themes, tab_pipeline = st.tabs(
    ["📊 Executive Summary", "🗂️ Theme Explorer", "⚙️ Pipeline & Methodology"]
)

# --- TAB 1: EXECUTIVE SUMMARY ---
with tab_overview:
    col_chart, col_info = st.columns([2, 1])

    with col_chart:
        st.subheader("Feedback Volume by Discovered Theme")
        chart_df = summary_df.set_index("Theme Name")[["Comments"]]
        st.bar_chart(chart_df, color="#4f46e5", height=280)

    with col_info:
        st.subheader("Dataset & Governance")
        st.info(f"**Active Source:** {data_badge}")
        st.markdown(
            f"""
            - **Vocabulary Size:** {vocab_size} unique n-grams
            - **PII Redaction:** Active (Emails, Phones, Roll IDs)
            - **Anonymity Floor:** Minimum `{min_cluster_size}` comments per theme
            """
        )

    st.subheader("Departmental Summary Table")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    csv_export = summary_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Summary Report (CSV)",
        data=csv_export,
        file_name="student_feedback_themes.csv",
        mime="text/csv",
    )

# --- TAB 2: THEME EXPLORER (Clean Expanders, No Text Clutter) ---
with tab_themes:
    st.subheader("Inspect Discovered Themes")
    st.markdown("Click on any theme below to expand its anonymized student comments.")

    for _, row in summary_df.iterrows():
        theme = row["Theme Name"]
        count = row["Comments"]
        share = row["Share (%)"]
        keywords = row["Top Keywords"]

        with st.expander(f"{theme}  —  {count} comments ({share}%)", expanded=False):
            st.markdown(f"**Top TF-IDF Terms:** `{keywords}`")
            st.markdown(f"**Most Representative Quote:** *{row['Representative Comment']}*")
            st.divider()

            items = cluster_map.get(theme, [])
            if not items:
                st.warning(f"Comments hidden because cluster size is below the anonymity threshold ({min_cluster_size}).")
            else:
                for idx, comment_text in enumerate(items, start=1):
                    st.markdown(f"{idx}. {comment_text}")

# --- TAB 3: PIPELINE & METHODOLOGY ---
with tab_pipeline:
    st.subheader("How Raw Text Becomes Actionable Themes")
    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("#### 1. Privacy & Clause Splitting")
        st.write(
            "Personally identifiable details (emails, phone numbers, roll numbers) are masked via regex. "
            "Compound sentences joined by *'but'* or *'however'* are split so mixed feedback routes to each relevant department."
        )

    with step2:
        st.markdown("#### 2. L2-Normalized TF-IDF")
        st.write(
            "Common English words and generic campus terms (*'university'*, *'semester'*) are removed. "
            "Unigrams and bigrams are weighted by rarity and normalized to unit length."
        )

    with step3:
        st.markdown("#### 3. Spherical K-Means")
        st.write(
            "Grouping L2-normalized vectors with Euclidean distance optimizes cosine similarity, "
            "allowing short and long student comments on the same issue to group together cleanly."
        )

    with st.expander("Preview Sample Before vs. After Preprocessing"):
        preview_df = pd.DataFrame(
            {
                "Original Comment": raw_comments[:5],
                "Anonymized Output": [anonymize_text(c) for c in raw_comments[:5]],
            }
        )
        st.table(preview_df)

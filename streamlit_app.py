import streamlit as st
import pandas as pd
import PyPDF2
from textblob import TextBlob
import plotly.express as px
import re

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Sentiment Dashboard",
    page_icon="📊",
    layout="wide"
)

# -------------------------------
# HEADER
# -------------------------------
st.markdown(
    """
    <h1 style='text-align: center; color: #4CAF50;'>
    📊 Product Review Sentiment Dashboard
    </h1>
    <p style='text-align: center; color: grey;'>
    Upload a PDF → Analyze customer sentiments → Visualize insights
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# -------------------------------
# FILE UPLOAD
# -------------------------------
uploaded_file = st.file_uploader(
    "📂 Upload your product review PDF",
    type=["pdf"]
)

# -------------------------------
# FUNCTIONS
# -------------------------------

def extract_text(pdf):
    reader = PyPDF2.PdfReader(pdf)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text


def split_reviews(text):
    reviews = re.split(r'\n\s*\n', text)

    # fallback if only 1 review
    if len(reviews) <= 1:
        reviews = re.split(r'Product:', text)
        reviews = [
            "Product: " + r.strip()
            for r in reviews
            if r.strip() and len(r.strip()) > 20
        ]
    else:
        reviews = [
            r.strip()
            for r in reviews
            if r.strip() and len(r.strip()) > 20
        ]

    return reviews


def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0.1:
        return "Positive", polarity
    elif polarity < -0.1:
        return "Negative", polarity
    return "Neutral", polarity


def build_df(reviews):
    data = []
    for i, r in enumerate(reviews):
        label, score = get_sentiment(r)

        data.append({
            "ID": i + 1,
            "Preview": r[:120] + "...",
            "Full Review": r,
            "Sentiment": label,
            "Polarity": round(score, 3)
        })
    return pd.DataFrame(data)


# -------------------------------
# MAIN
# -------------------------------
if uploaded_file:

    with st.spinner("🔍 Analyzing reviews..."):
        text = extract_text(uploaded_file)

    if not text:
        st.error("❌ No readable text found in PDF")
        st.stop()

    reviews = split_reviews(text)

    if len(reviews) == 0:
        st.warning("⚠️ No valid reviews detected")
        st.stop()

    df = build_df(reviews)

    st.success(f"✅ Successfully analyzed {len(df)} reviews")

    st.markdown("---")

    # -------------------------------
    # METRICS
    # -------------------------------
    st.subheader("📊 Overview")

    total = len(df)
    pos = (df["Sentiment"] == "Positive").sum()
    neg = (df["Sentiment"] == "Negative").sum()
    neu = (df["Sentiment"] == "Neutral").sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Reviews", total)
    col2.metric("Positive 😊", pos)
    col3.metric("Negative 😡", neg)
    col4.metric("Neutral 😐", neu)

    st.markdown("---")

    # -------------------------------
    # CHARTS
    # -------------------------------
    st.subheader("📈 Insights")

    color_map = {
        "Positive": "#4CAF50",
        "Negative": "#F44336",
        "Neutral": "#2196F3"
    }

    col1, col2 = st.columns(2)

    # Pie Chart
    fig1 = px.pie(
        df,
        names="Sentiment",
        color="Sentiment",
        color_discrete_map=color_map,
        hole=0.4
    )
    col1.plotly_chart(fig1, use_container_width=True)

    # Bar Chart
    count_df = df["Sentiment"].value_counts().reset_index()
    count_df.columns = ["Sentiment", "Count"]

    fig2 = px.bar(
        count_df,
        x="Sentiment",
        y="Count",
        color="Sentiment",
        color_discrete_map=color_map,
        text="Count"
    )
    col2.plotly_chart(fig2, use_container_width=True)

    # Histogram
    fig3 = px.histogram(
        df,
        x="Polarity",
        nbins=30,
        title="Polarity Distribution"
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("---")

    # -------------------------------
    # FILTER + TABLE
    # -------------------------------
    st.subheader("🔍 Explore Reviews")

    selected = st.multiselect(
        "Filter by sentiment",
        ["Positive", "Negative", "Neutral"],
        default=["Positive", "Negative", "Neutral"]
    )

    filtered_df = df[df["Sentiment"].isin(selected)]

    st.dataframe(filtered_df, use_container_width=True)

    st.markdown("---")

    # -------------------------------
    # REVIEW VIEWER
    # -------------------------------
    st.subheader("📌 Review Details")

    review_id = st.selectbox("Select Review ID", df["ID"])

    row = df[df["ID"] == review_id].iloc[0]

    st.markdown(f"""
    **Sentiment:** {row['Sentiment']}  
    **Polarity Score:** {row['Polarity']}
    """)

    st.info(row["Full Review"])

    st.markdown("---")

    # -------------------------------
    # DOWNLOAD
    # -------------------------------
    st.subheader("⬇️ Export")

    st.download_button(
        "Download CSV",
        df.to_csv(index=False),
        file_name="sentiment_analysis.csv",
        mime="text/csv"
    )
# ===============================================
# CORD-19 Data Explorer
# Python 3.7+, pandas, matplotlib, seaborn, Streamlit
# ===============================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# -------------------------
# Part 1: Load Data
# -------------------------
st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers using metadata.csv")

# Load CSV file (replace with path to your metadata.csv)
@st.cache_data
def load_data():
    df = pd.read_csv("metadata.csv", low_memory=False)
    return df

df = load_data()

# Show raw data sample
st.subheader("Sample of the dataset")
st.dataframe(df.head(10))

# Basic info
st.subheader("Basic Information")
st.write(f"Dataset has {df.shape[0]} rows and {df.shape[1]} columns")
st.write("Column data types:")
st.write(df.dtypes)
st.write("Missing values in key columns:")
st.write(df.isnull().sum().sort_values(ascending=False))

# -------------------------
# Part 2: Data Cleaning
# -------------------------
# Convert date column
if "publish_time" in df.columns:
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    df["year"] = df["publish_time"].dt.year

# Abstract word count
if "abstract" in df.columns:
    df["abstract_word_count"] = df["abstract"].fillna("").apply(lambda x: len(str(x).split()))

st.subheader("Data Cleaning Summary")
st.write("First 5 rows after cleaning:")
st.dataframe(df.head())

# -------------------------
# Part 3: Analysis & Visualization
# -------------------------

# 1️⃣ Publications by Year
st.subheader("Publications by Year")
if "year" in df.columns:
    year_counts = df["year"].value_counts().sort_index()
    fig, ax = plt.subplots()
    sns.barplot(x=year_counts.index, y=year_counts.values, palette="viridis", ax=ax)
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Publications")
    st.pyplot(fig)

# 2️⃣ Top Journals
st.subheader("Top Journals by Number of Publications")
if "journal" in df.columns:
    top_journals = df["journal"].value_counts().head(10)
    fig2, ax2 = plt.subplots()
    sns.barplot(x=top_journals.values, y=top_journals.index, palette="magma", ax=ax2)
    ax2.set_xlabel("Number of Publications")
    ax2.set_ylabel("Journal")
    st.pyplot(fig2)

# 3️⃣ Word Cloud of Titles
st.subheader("Word Cloud of Paper Titles")
if "title" in df.columns:
    text = " ".join(df["title"].dropna().astype(str))
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    ax3.imshow(wordcloud, interpolation="bilinear")
    ax3.axis("off")
    st.pyplot(fig3)

# 4️⃣ Source Distribution (if 'source_x' exists)
if "source_x" in df.columns:
    st.subheader("Distribution by Source")
    source_counts = df["source_x"].value_counts().head(10)
    fig4, ax4 = plt.subplots()
    sns.barplot(x=source_counts.values, y=source_counts.index, palette="coolwarm", ax=ax4)
    ax4.set_xlabel("Count")
    ax4.set_ylabel("Source")
    st.pyplot(fig4)

# -------------------------
# Part 4: Interactive Filters
# -------------------------
st.sidebar.subheader("Filters")

# Filter by year
if "year" in df.columns:
    min_year = int(df["year"].min())
    max_year = int(df["year"].max())
    year_range = st.sidebar.slider("Select Year Range", min_year, max_year, (min_year, max_year))
    filtered_df = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]
    st.write(f"Filtered dataset contains {filtered_df.shape[0]} rows")
    st.dataframe(filtered_df.head(10))

# Filter by journal
if "journal" in df.columns:
    journals = st.sidebar.multiselect("Select Journals", options=df["journal"].dropna().unique())
    if journals:
        filtered_df = filtered_df[filtered_df["journal"].isin(journals)]
        st.write(f"After journal filter: {filtered_df.shape[0]} rows")
        st.dataframe(filtered_df.head(10))

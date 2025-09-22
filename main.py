# --- Step 1: Import all necessary libraries ---
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import re
from wordcloud import WordCloud

# --- Step 2: Data Loading and Basic Exploration ---
# Load the metadata.csv file into a pandas DataFrame.
try:
    df = pd.read_csv('metadata.csv', low_memory=False)
except FileNotFoundError:
    st.error("Error: 'metadata.csv' not found. Please download the file and place it in the same directory.")
    st.stop()

# Display basic information about the dataset in the Streamlit app.
st.sidebar.header("Data Overview")
st.sidebar.write(f"**Total Papers:** {df.shape[0]}")
st.sidebar.write(f"**Total Columns:** {df.shape[1]}")

st.sidebar.subheader("Missing Values")
missing_values = df.isnull().sum()
important_cols_missing = missing_values[['title', 'abstract', 'publish_time', 'journal']]
st.sidebar.write(important_cols_missing)

# --- Step 3: Data Cleaning and Preparation ---
# Drop rows with missing values in the 'title' and 'abstract' columns.
df_cleaned = df.dropna(subset=['title', 'abstract']).copy()

# Convert the 'publish_time' column to datetime objects.
df_cleaned['publish_time'] = pd.to_datetime(df_cleaned['publish_time'], errors='coerce')

# Filter out rows with invalid dates and create a 'year' column.
df_cleaned = df_cleaned.dropna(subset=['publish_time'])
df_cleaned['year'] = df_cleaned['publish_time'].dt.year

# Create an abstract word count column.
df_cleaned['abstract_word_count'] = df_cleaned['abstract'].apply(lambda x: len(str(x).split()))

# --- Step 4: Data Analysis and Visualization ---

# Count papers by publication year.
yearly_counts = df_cleaned['year'].value_counts().sort_index()

# Identify top journals.
top_journals = df_cleaned['journal'].value_counts().nlargest(10)

# Find most frequent words in titles.
all_titles = ' '.join(df_cleaned['title']).lower()
words = re.findall(r'\b\w+\b', all_titles)
stop_words = set(['the', 'and', 'of', 'in', 'a', 'to', 'for', 'with', 'on', 'is', 'that', 'from', 'an', 'as', 'by', 'at'])
filtered_words = [word for word in words if word not in stop_words and len(word) > 2]
word_counts = Counter(filtered_words)

# --- Step 5: Streamlit Application ---
# Build a simple Streamlit app.
st.title("CORD-19 Data Explorer")
st.write("A simple exploration of COVID-19 research papers.")

# Add a year range slider for interactive filtering.
min_year = int(df_cleaned['year'].min())
max_year = int(df_cleaned['year'].max())
selected_years = st.slider("Select Year Range", min_year, max_year, (min_year, max_year))

# Filter data based on the slider selection.
df_filtered = df_cleaned[(df_cleaned['year'] >= selected_years[0]) & (df_cleaned['year'] <= selected_years[1])]

# Display a sample of the data.
st.subheader("Sample of Filtered Data")
st.dataframe(df_filtered[['title', 'abstract', 'publish_time', 'journal']].head())

# Display visualizations.
st.subheader("Publications by Year")
# Plot number of publications over time.
fig, ax = plt.subplots()
publications_by_year = df_filtered['year'].value_counts().sort_index()
ax.bar(publications_by_year.index, publications_by_year.values, color='skyblue')
ax.set_title("Number of Publications Over Time")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Papers")
st.pyplot(fig)

st.subheader("Top 10 Publishing Journals")
# Create a bar chart of top publishing journals.
fig, ax = plt.subplots()
top_journals_filtered = df_filtered['journal'].value_counts().nlargest(10)
top_journals_filtered.plot(kind='barh', ax=ax, color='lightgreen')
ax.set_title("Top 10 Journals by Paper Count")
ax.set_xlabel("Number of Papers")
ax.set_ylabel("Journal")
st.pyplot(fig)

st.subheader("Word Cloud of Paper Titles")
# Generate and display a word cloud.
wordcloud_text = ' '.join(df_filtered['title']).lower()
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(wordcloud_text)
fig, ax = plt.subplots()
ax.imshow(wordcloud, interpolation='bilinear')
ax.axis("off")
st.pyplot(fig)

st.subheader("Abstract Word Count Distribution")
# Plot distribution of paper counts by source.
fig, ax = plt.subplots()
df_filtered['abstract_word_count'].plot(kind='hist', bins=50, ax=ax, color='coral')
ax.set_title("Distribution of Abstract Word Counts")
ax.set_xlabel("Abstract Word Count")
ax.set_ylabel("Number of Papers")
st.pyplot(fig)

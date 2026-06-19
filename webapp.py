import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Load dataset
df = pd.read_csv("spam.csv", encoding='latin-1')

# Keep required columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Convert labels
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Inputs and outputs
X = df['message']
y = df['label']

# Text vectorization
cv = CountVectorizer()
X = cv.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# ---------------------------
# STREAMLIT UI
# ---------------------------

st.title("Spam Email Classifier")

user_input = st.text_area("Enter your message")

if st.button("Predict"):

    data = cv.transform([user_input])

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("Spam Message")
    else:
        st.success("Not Spam Message")
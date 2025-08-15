import streamlit as st
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os

# Load data
train_data = pd.read_csv("both_train.csv")
val_data = pd.read_csv("both_val.csv")

def preprocess_text(df):
    df["text"] = df["title"] + " " + df["post"]  # Combine title and post
    return df[["title", "post", "text", "class_name"]]

# Preprocess data
train_data = preprocess_text(train_data)
val_data = preprocess_text(val_data)

# Text vectorization
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_train = tfidf.fit_transform(train_data["text"])
X_val = tfidf.transform(val_data["text"])

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, train_data["class_name"])

# Define save path dynamically
save_dir = "models"
os.makedirs(save_dir, exist_ok=True)
model_path = os.path.join(save_dir, "best_model_lr.pkl")
vectorizer_path = os.path.join(save_dir, "tfidf_vectorizer.pkl")

# Save model and vectorizer
joblib.dump(model, model_path)
joblib.dump(tfidf, vectorizer_path)

# Streamlit App
st.title("Mental Health Analysis Through Social Media Posts")

# Load trained model and vectorizer
model = joblib.load(model_path)
tfidf = joblib.load(vectorizer_path)

# File upload for selecting existing posts
uploaded_file = st.file_uploader("Upload CSV file to select existing posts", type=["csv"])

df = None
post_input = None

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    if "title" in df.columns and "post" in df.columns:
        selected_row = st.selectbox("Select an entry from the dataset", df.index, format_func=lambda x: f"Title: {df.loc[x, 'title']} | Post: {df.loc[x, 'post'][:50]}...")
        title_input = df.loc[selected_row, "title"]
        post_input = df.loc[selected_row, "post"]
        
        st.write(f"### Selected Title: {title_input}")
        st.write(f"### Selected Post: {post_input}")
    else:
        st.error("Uploaded CSV must contain 'title' and 'post' columns.")

# Allow user to input post manually if no selection is made
if not post_input:
    st.write("Or enter the post manually:")
    post_input = st.text_area("Enter Post:")

if st.button("Predict"):
    if post_input:
        input_vector = tfidf.transform([post_input])
        prediction = model.predict(input_vector)[0]
        if prediction.lower() in ["happy", "joyful", "excited", "content", "grateful"]:
            prediction = "None"
        st.write(f"### Predicted Category: {prediction}")
    else:
        st.error("Please provide a post.")
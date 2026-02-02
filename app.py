import streamlit as st
import pickle
import re
import numpy as np
import os

import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------- NLTK SETUP --------------------
nltk.download('punkt')
nltk.download("punkt_tab")
nltk.download('wordnet')

# -------------------- PATHS --------------------
MODEL_PATH = "sentiment_gru_model.keras"
TOKENIZER_PATH = "tokenizer.pkl"

# -------------------- LOAD MODEL & TOKENIZER --------------------
@st.cache_resource
def load_assets():
    if not os.path.exists(MODEL_PATH):
        st.error(f"GRU model not found at {MODEL_PATH}")
        return None, None

    if not os.path.exists(TOKENIZER_PATH):
        st.error(f"Tokenizer not found at {TOKENIZER_PATH}")
        return None, None

    try:
        model = load_model(MODEL_PATH)
        with open(TOKENIZER_PATH, "rb") as f:
            tokenizer = pickle.load(f)
        return model, tokenizer
    except Exception as e:
        st.error(f"Error loading assets: {e}")
        return None, None


model, tokenizer = load_assets()

# -------------------- PREPROCESSING --------------------
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\@\w+|\#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\n|\xa0", " ", text)
    return text

def preprocess_text(text):
    text = clean_text(text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return tokens

# -------------------- PREDICTION --------------------
SENTIMENT_MAP = {
    0: "Negative",
    1: "Positive",
    2: "Neutral"
}

MAXLEN = 110  # from your GRU notebook

def predict_sentiment(text, model, tokenizer):
    if not text or model is None or tokenizer is None:
        return None

    try:
        tokens = preprocess_text(text)
        sequence = tokenizer.texts_to_sequences([tokens])
        padded = pad_sequences(
            sequence,
            maxlen=MAXLEN,
            padding="post",
            truncating="post"
        )

        prediction = model.predict(padded)
        predicted_class = np.argmax(prediction[0])

        return SENTIMENT_MAP[predicted_class]

    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None

# -------------------- STREAMLIT UI --------------------
st.title("GRU-Based Sentiment Analyzer")
st.write(
    "Analyze comments using a **GRU-based deep learning model** "
    "to predict **Positive, Negative, or Neutral** sentiment."
)

st.text_area("Enter a comment:", height=150, key="input_text")

if st.button("Analyze Sentiment"):
    user_text = st.session_state.input_text

    if user_text.strip():
        with st.spinner("Analyzing sentiment..."):
            sentiment = predict_sentiment(user_text, model, tokenizer)

        if sentiment:
            st.subheader("Predicted Sentiment")
            st.success(sentiment)
        else:
            st.warning("Unable to analyze sentiment.")
    else:
        st.warning("Please enter some text.")

if st.button("Clear"):
    st.session_state.input_text = ""
    st.rerun()

# -------------------- SIDEBAR --------------------
st.sidebar.title("About the Model")

st.sidebar.markdown("""
This model is a **Gated Recurrent Unit (GRU)** based neural network trained
for **multi-class sentiment analysis** on Reddit comments.
""")

st.sidebar.subheader("Project Highlights")
st.sidebar.markdown("""
- **Data Source:** Reddit API  
- **Sentiment Labels:** Positive, Negative, Neutral  
- **Tokenizer Vocabulary:** 15,000 words  
- **Sequence Length:** 110  
- **Embedding + GRU architecture**
- **Test Accuracy:** ~85%
""")

st.sidebar.subheader("Model Architecture")
st.sidebar.markdown("""
1. **Embedding Layer**  
   - vocab_size = 15000  
   - output_dim = 128  

2. **GRU Layer**  
   - units = 64  

3. **Dense Output Layer**  
   - units = 3  
   - activation = softmax
""")

st.sidebar.subheader("Preprocessing Steps")
st.sidebar.markdown("""
1. Lowercasing  
2. URL & special character removal  
3. Tokenization (NLTK)  
4. Lemmatization  
5. Padding to fixed length
""")

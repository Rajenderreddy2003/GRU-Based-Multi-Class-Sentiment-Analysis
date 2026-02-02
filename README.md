# GRU-Based Multi-Class Sentiment Analysis

A **deep learning–based sentiment analysis system** built using **Gated Recurrent Units (GRU)** to classify Reddit comments into **Positive, Negative, or Neutral** sentiments.
The model is deployed as an interactive **Streamlit web app** on **Hugging Face Spaces**.

**Live Demo:**
[https://huggingface.co/spaces/Rajenderreddy2003/GRU-Based-Multi-Class-Sentiment-Analysis](https://huggingface.co/spaces/Rajenderreddy2003/GRU-Based-Multi-Class-Sentiment-Analysis)

---

## Project Overview

This project is an extension of an earlier **LSTM-based sentiment analysis system**, redesigned using **GRU** to achieve:

* Faster training
* Fewer parameters
* Comparable or improved performance

The model was trained on Reddit comments collected from multiple subreddits and programmatically labeled using **VADER sentiment analysis**.

---

## Model Details

* **Model Type:** Recurrent Neural Network (GRU)
* **Task:** Multi-class sentiment classification
* **Classes:**

  * Positive
  * Negative
  * Neutral
* **Output Activation:** Softmax
* **Loss Function:** Categorical Crossentropy

---

## Model Architecture

1. **Embedding Layer**

   * Vocabulary size: 15,000
   * Embedding dimension: 128

2. **GRU Layer**

   * Units: 64

3. **Dense Output Layer**

   * Units: 3
   * Activation: Softmax

---

## Dataset & Training

* **Data Source:** Reddit API
  (e.g., r/AskReddit, r/worldnews, etc.)
* **Data Labeling:**

  * Rule-based labeling using **VADER**
* **Class Imbalance Handling:**

  * Balanced dataset using sampling techniques
* **Sequence Length:** 110 tokens
* **Tokenizer:** Keras Tokenizer (saved and reused during inference)

---

## Text Preprocessing Pipeline

The following preprocessing steps are applied before prediction:

1. Convert text to lowercase
2. Remove URLs, mentions, hashtags, and special characters
3. Tokenize text using **NLTK**
4. Lemmatize tokens using **WordNet Lemmatizer**
5. Pad sequences to a fixed length

---

## Web Application (Streamlit)

The project includes a **Streamlit-based UI** that allows users to:

* Enter a Reddit comment or any text
* Instantly receive sentiment predictions
* Clear input and test multiple samples

---

## Deployment

The application is deployed on **Hugging Face Spaces** using Streamlit.

**Deployment Link:**
[https://huggingface.co/spaces/Rajenderreddy2003/GRU-Based-Multi-Class-Sentiment-Analysis](https://huggingface.co/spaces/Rajenderreddy2003/GRU-Based-Multi-Class-Sentiment-Analysis)

---

## Project Structure

```
├── app.py                         # Streamlit application
├── sentiment_gru_model.keras      # Trained GRU model
├── tokenizer.pkl                  # Saved tokenizer
├── Sentiment_Analysis_Using_GRU.ipynb
├── requirements.txt
└── README.md
```

---

## Tech Stack

* **Python**
* **TensorFlow / Keras**
* **NLTK**
* **NumPy**
* **Streamlit**
* **Hugging Face Spaces**
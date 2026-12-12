# Amazon Fine Food Reviews — Sentiment Analysis

## Project Overview
An end-to-end NLP and sentiment classification project on **568,454** English product reviews from Amazon (1999–2012) to extract customer feedback patterns and automate review sentiment prediction.

## Dataset
- **Size:** 568,454 reviews | 256,059 users | 74,258 food products.
- **Label Mapping:** Ratings 1–2 (Negative), 3 (Neutral), 4–5 (Positive).
- **Source:** [Amazon Fine Food Reviews (Kaggle / SNAP)](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)

## Tools & Technologies
- **Python:** Pandas, NumPy, NLTK, Regex, Scikit-learn, TensorFlow/Keras
- **Visualization:** Matplotlib, Seaborn, WordCloud

## Workflow
1. **Text Preprocessing:** HTML tag removal, regex cleaning, lowercasing, tokenization, stopword removal, and stemming.
2. **Feature Extraction:** TF-IDF (`ngram_range=(1,2)`, 10,000 features) for traditional ML models; Keras Word Embeddings for Bi-LSTM.
3. **Modeling & Tuning:** Benchmarked Logistic Regression, Multinomial Naive Bayes, Random Forest (tuned via GridSearchCV), and Bidirectional LSTM.

## Results
- **Best Model:** Tuned **Random Forest (TF-IDF)** (`max_depth=40`, `n_estimators=300`) achieved **84.7% accuracy** and **0.92 F1-score** on Positive reviews.
- **Baseline & Deep Learning:** Logistic Regression reached **78.2%** accuracy (3 classes); Bi-LSTM reached **73.5%** accuracy on fine-grained 5-star prediction and was wrapped into an interactive rating prediction function.

## Demo Video
👉 [Watch Project Walkthrough on YouTube](https://www.youtube.com/watch?v=OkHtfPLWBL8)
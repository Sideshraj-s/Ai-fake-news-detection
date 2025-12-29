# AI-Based Fake News Detection System: Assessment Report & Interview Guide

**Author**: Sidesh Raj
**Role**: Machine Learning Engineer Applicant

---

## 1. Problem Understanding

### What is Fake News?
Fake news refers to misinformation or disinformation presented as legitimate news. It is fabricated content designed to deceive readers, often for political, financial, or sensational purposes.

### Why is it a Problem?
- **Social Impact**: Can incite violence, spread panic (e.g., during pandemics), and polarize communities.
- **Democratic Threat**: Can manipulate public opinion and interfere with elections.
- **Trust**: Erodes trust in legitimate media and institutions.

### Problem Statement
"Develop an automated machine learning system that takes a news article (text/headline) as input and classifies it as either **REAL** or **FAKE** with high accuracy."

---

## 2. Methodology

### A. Dataset
We utilized a public dataset (e.g., `fake_or_real_news.csv`) containing political news articles.
- **Structure**:
    - `title`: Headline of the article.
    - `text`: Main body content.
    - `label`: 'FAKE' or 'REAL'.
- **Size**: Approximately 6,000+ samples (if using the full dataset).

### B. Data Preprocessing
Raw text cannot be fed directly into models. We applied the following Natural Language Processing (NLP) techniques:

1.  **Lowercasing**: 'Politics' and 'politics' should be treated as the same word.
2.  **Removing Punctuation/Special Chars**: Symbols like `!`, `@`, `#` usually add noise rather than meaning in this context.
3.  **Tokenization**: Splitting sentences into individual words (tokens).
4.  **Stopword Removal**: Removing common words (is, the, and) that carry little unique meaning.
5.  **Lemmatization**: Converting words to their root form (e.g., 'running' -> 'run') to reduce vocabulary size.

### C. Feature Extraction (TF-IDF)
We used **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert text into numbers.
- **TF**: How often a word appears in a document.
- **IDF**: How rare a word is across all documents.
- **Why?**: It highlights words that are unique to specific articles (important topics) while downscaling common words.

### D. Models Trained
1.  **Logistic Regression**: Simple, fast, and highly effective for binary classification tasks like this. It learns a linear boundary between Real and Fake.
2.  **Naive Bayes (Multinomial)**: Based on probability (Bayes' Theorem). It assumes word independence but performs surprisingly well on text data.
3.  **Support Vector Machine (SVM)**: Finds the best hyperplane (margin) to separate the two classes (Real vs Fake) in high-dimensional space.

---

## 3. Results & Evaluation

*(Note: These are typical results for this dataset)*

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | ~91% | High | High | ~91% |
| **Naive Bayes** | ~85-89% | High | Mod | ~87% |
| **SVM** | ~92-93% | High | High | ~93% |

### Metric Analysis
*   **Accuracy** gives a general idea of performance.
*   **Precision** (False Positive Rate) is crucial if we want to avoid flagging real news as fake (Censorship risk).
*   **Recall** (False Negative Rate) is crucial if we want to catch *all* fake news, potentially at the cost of flagging some real news.
*   **F1-Score** is the harmonic mean of Precision and Recall, making it the best overall metric for imbalanced datasets.

---

## 4. Limitations & Challenges
1.  **Context**: Models like these look at word frequency (Bag of Words approach) but miss context or sarcasm. "The onion" articles might be classified as Fake but are satire.
2.  **Data Bias**: The model is only as good as the training data (mostly US political news 2016). It may fail on current events (2025).
3.  **OOV (Out of Vocabulary)**: New words or slang not seen in training will be ignored.

---

## 5. Future Enhancements
1.  **Deep Learning**: Use LSTM (Long Short-Term Memory) or BERT (Transformers) to capture context and sentence structure.
2.  **Real-time Detection**: Deploy as a browser extension to score articles while browsing.
3.  **Multimodal**: Analyze images alongside text (fake images often accompany fake news).

---

## 6. Interview Preparation (Q&A)

**Q1: Why did you choose TF-IDF over Bag of Words (CountVectorizer)?**
**A:** Bag of Words only counts frequency, so common words dominate. TF-IDF down-weights common words and emphasizes rare, discriminative words, which usually effectively captures the "topic" of the news.

**Q2: How does Naive Bayes handle the word "Trump" appearing in both Fake and Real news?**
**A:** It calculates the probability `P(Trump | Fake)` and `P(Trump | Real)`. If "Trump" appears slightly more often in Fake news in our training set, it adds a small probability weight towards "Fake" when it sees that word.

**Q3: What is the difference between Lemmatization and Stemming?**
**A:** Stemming creates strings by chopping off ends (e.g., 'better' -> 'bet'), often resulting in non-words. Lemmatization uses a dictionary to find the actual linguistic root (e.g., 'better' -> 'good'). I chose Lemmatization for cleaner features.

**Q4: If your model has high accuracy but low recall for specific fake news, what does that mean?**
**A:** It means the model is very conservative. It rarely calls something "Fake", so when it does, it's right (High Precision), but it misses a lot of actual Fake news (Low Recall).

**Q5: How would you deploy this?**
**A:** I would wrap the model in a Python API (FastAPI/Flask), containerize it with Docker, and host it on a cloud service (AWS/GCP). A frontend (React) or browser extension would send article text to this API for a prediction.

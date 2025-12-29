import pandas as pd
import numpy as np
import re
import sys
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import io
import requests

# Ensure NLTK resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    print("Downloading NLTK resources...")
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')

# ==========================================
# 1. Dataset Loading & Setup
# ==========================================
def load_data():
    """
    Attempts to download a public dataset. 
    Falls back to synthetic data if download fails.
    """
    print("\n[Step 1] Loading Dataset...")
    
    # URL for a subset of the Fake News Dataset (GeorgeMcIntire)
    # This is a commonly used dataset for this problem
    url = "https://raw.githubusercontent.com/joolsa/fake_real_news_dataset/master/fake_or_real_news.csv"
    
    try:
        print(f"Attempting to download from {url}...")
        response = requests.get(url)
        if response.status_code == 200:
            df = pd.read_csv(io.StringIO(response.content.decode('utf-8')))
            print("Dataset downloaded successfully!")
            # The dataset usually has 'title', 'text', 'label'
            # We will construct a 'content' column combining title and text for better features
            df['content'] = df['title'] + " " + df['text']
            
            # Map labels to binary if not already (FAKE/REAL -> 1/0 or similar)
            # Let's see unique labels
            print(f"Labels found: {df['label'].unique()}")
            return df[['content', 'label']]
        else:
            print("Download failed, status code:", response.status_code)
    except Exception as e:
        print(f"Error downloading dataset: {e}")

    print("Falling back to Synthetic Dataset for demonstration purposes.")
    # Create a synthetic dataset
    data = {
        'content': [
            "Breaking: Aliens land in New York! Government confirms contact.",
            "Study shows drinking water helps hydration and health.",
            "Celebrity secretly admits to being a lizard person in leaked audio.",
            "Stock market closes higher today amidst positive economic reports.",
            "Scientist claims the moon is actually made of cheese.",
            "Local elections to be held next Tuesday, remember to vote.",
            "New miracle cure for all diseases discovered by teenager in basement.",
            "Tips for maintaining a healthy garden during summer.",
            "Government banning all pets starting tomorrow!",
            "NASA launches new satellite to monitor climate change."
        ] * 10, # Multiply to get enough samples for split
        'label': ['FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL', 'FAKE', 'REAL'] * 10
    }
    return pd.DataFrame(data)

# ==========================================
# 2. Data Preprocessing
# ==========================================
def preprocess_text(text):
    """
    Cleans text data:
    - Lowercasing
    - Removing non-alphabetic characters
    - Removing stopwords
    - Lemmatization
    """
    # 1. Lowercasing
    text = text.lower()
    
    # 2. Remove punctuation and special characters (keep only alphabets)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # 3. Tokenization (split by space)
    tokens = text.split()
    
    # 4. Remove Stopwords & 5. Lemmatization
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    clean_tokens = [
        lemmatizer.lemmatize(word) 
        for word in tokens 
        if word not in stop_words
    ]
    
    return " ".join(clean_tokens)

# ==========================================
# 3. Feature Extraction (TF-IDF)
# ==========================================
def extract_features(corpus):
    print("\n[Step 2] Extracting Features (TF-IDF)...")
    # TfidfVectorizer converts text to a matrix of TF-IDF features
    tfidf = TfidfVectorizer(max_features=5000) 
    X = tfidf.fit_transform(corpus).toarray()
    return X, tfidf

# ==========================================
# 4. Model Building & Evaluation
# ==========================================
def train_and_evaluate(X, y):
    print("\n[Step 3] Splitting Data & Training Models...")
    
    # Split into Train and Test sets (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Logistic Regression": LogisticRegression(),
        "Naive Bayes": MultinomialNB(),
        "Support Vector Machine": SVC(kernel='linear', probability=True)
    }
    
    results = {}
    trained_models = {}
    
    print(f"\n{'Model':<25} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 75)
    
    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Evaluate
        # Note: pos_label depends on your dataset. Usually 'FAKE' or 1.
        # We need to detect which is the 'positive' class (Fake News)
        # For 'FAKE'/'REAL' strings, we need to specify pos_label or map to 0/1
        # Let's auto-detect unique labels
        unique_labels = list(set(y))
        pos_label = 'FAKE' if 'FAKE' in unique_labels else unique_labels[0]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=pos_label, average='binary', zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=pos_label, average='binary', zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=pos_label, average='binary', zero_division=0)
        
        results[name] = {'Accuracy': acc, 'F1-Score': f1}
        
        print(f"{name:<25} | {acc:.4f}     | {prec:.4f}     | {rec:.4f}     | {f1:.4f}")
        
    return trained_models

# ==========================================
# 5. Prediction System
# ==========================================
def predict_news(text, vectorizer, model):
    processed_text = preprocess_text(text)
    vectorized_text = vectorizer.transform([processed_text]).toarray()
    prediction = model.predict(vectorized_text)[0]
    
    # Get probability if supported
    prob = "N/A"
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vectorized_text)
        # Assuming classes_ are sorted, but let's just get max prob
        prob = f"{max(probs[0]):.2f}"
            
    return prediction, prob

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    # 1. Load Data
    df = load_data()
    print(f"Data Loaded. Shape: {df.shape}")
    print(df.head())
    
    # 2. Preprocess
    print("\n[Step 1.b] Preprocessing text...")
    df['clean_content'] = df['content'].apply(preprocess_text)
    print("Preprocessing complete. Example:")
    print(f"Original: {df['content'].iloc[0][:50]}...")
    print(f"Clean: {df['clean_content'].iloc[0][:50]}...")
    
    # 3. Features
    X, vectorizer = extract_features(df['clean_content'])
    y = df['label']
    
    # 4. Train & Eval
    models = train_and_evaluate(X, y)
    
    # 5. Prediction System
    if len(sys.argv) > 1:
        # If user provided a headline in command line arguments
        user_input = " ".join(sys.argv[1:])
        print(f"\n[Step 4] User Input Prediction")
        # Use Logistic Regression as it's the best baseline
        best_model = models["Logistic Regression"]
        pred, conf = predict_news(user_input, vectorizer, best_model)
        print(f"\nArticle: '{user_input}'")
        print(f"Prediction: {pred} (Confidence: {conf})")
    else:
        # Default Demo
        print("\n[Step 4] Prediction Demo")
        
        # Use Logistic Regression for demo as it's often a good baseline
        best_model = models["Logistic Regression"]
        
        test_samples = [
            "Pope Francis shocks world by endorsing Donald Trump for president.", # Typical fake news headline
            "The US economy added 200,000 jobs last month, beating expectations." # Typical real news
        ]
        
        print("\nTesting with custom samples using Logistic Regression:")
        for sample in test_samples:
            pred, conf = predict_news(sample, vectorizer, best_model)
            print(f"\nArticle: '{sample}'")
            print(f"Prediction: {pred} (Confidence: {conf})")
    
    print("\nAnalysis Complete.")

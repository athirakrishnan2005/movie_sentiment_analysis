import nltk
from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

def train_sentiment_model():
    print("📥 Loading dataset...")

    documents = []
    labels = []

    for fileid in movie_reviews.fileids('pos'):
        words = ' '.join(movie_reviews.words(fileid))
        documents.append(words)
        labels.append(1)

    for fileid in movie_reviews.fileids('neg'):
        words = ' '.join(movie_reviews.words(fileid))
        documents.append(words)
        labels.append(0)

    print(f"📊 Total reviews: {len(documents)}")

    X_train, X_test, y_train, y_test = train_test_split(
        documents, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print("🔄 Converting text to numbers (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("🤖 Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Accuracy: {accuracy:.2%}")

    print("💾 Saving model...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'sentiment_model.joblib')
    vectorizer_path = os.path.join(base_dir, 'tfidf_vectorizer.joblib')

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    print("✅ Model training complete!")
    print("📁 Files created:")
    print(f"   - {model_path}")
    print(f"   - {vectorizer_path}")

if __name__ == '__main__':
    nltk.download('movie_reviews')
    train_sentiment_model()

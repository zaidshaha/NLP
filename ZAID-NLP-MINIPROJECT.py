"""
Mini Project: Sentiment Analyzer (NLP)
--------------------------------------
Classifies a text review as POSITIVE or NEGATIVE.
Dataset: NLTK movie_reviews (2000 reviews, auto-downloaded). Falls back to a tiny
built-in sample if the download fails (accuracy will then be poor - too little data).

Pipeline:
  1. Text cleaning (lowercase, remove punctuation/numbers)
  2. Feature extraction with TF-IDF (unigrams + bigrams)
  3. Classification with Logistic Regression
  4. Evaluation (accuracy, confusion matrix) + interactive prediction

Install:  pip install scikit-learn pandas nltk
Run:      python sentiment_analyzer.py
Optional: python sentiment_analyzer.py --csv your_data.csv
          (CSV needs two columns: text,label  where label is 1=positive, 0=negative)
"""

import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------- dataset
POSITIVE = [
    "I loved this movie, it was fantastic",
    "Brilliant acting and a gripping plot",
    "The pasta was delicious and the waiters were friendly",
    "Amazing phone, the camera is superb",
    "Best laptop I have owned, fast and reliable",
    "A wonderful trip, highly recommend the resort",
    "Excellent delivery, arrived early and well packed",
    "Great battery life and a lovely screen",
    "Easy to set up and a pleasure to use",
    "A masterpiece, I enjoyed every minute of it",
    "Worth every rupee, great value",
    "The room was spotless, cozy and comfortable",
    "Superb quality, exceeded what I expected",
    "I could not put this novel down, so enjoyable",
    "Helpful staff who solved my problem quickly",
    "Incredible concert, the band was awesome",
    "Smooth performance and a stunning design",
    "Love these headphones, the sound is crisp",
    "Charming story with a satisfying ending",
    "The teacher explained everything clearly, great course",
    "Very happy with the service, will come again",
    "Cheerful atmosphere and tasty coffee",
    "Impressive features, simple and powerful app",
    "A heartwarming film that made me smile",
    "Fast shipping and the product is perfect",
    "Comfortable shoes, great fit and nice look",
    "The game is fun, addictive and beautifully made",
    "Outstanding support, polite and professional",
    "Really pleased, it works flawlessly",
    "A delightful read with memorable characters",
]
NEGATIVE = [
    "I hated that film, it was dull and slow",
    "Awful acting and a predictable plot",
    "The soup arrived cold and the waiter was rude",
    "Terrible phone, the camera is blurry",
    "Worst laptop ever, it crashes constantly",
    "A disappointing trip, the resort was a letdown",
    "Late delivery and the box was damaged",
    "Poor battery life and a cracked screen",
    "Confusing setup and frustrating to use",
    "Complete waste of time, I regret watching it",
    "Overpriced and not worth the money",
    "The room was filthy, noisy and uncomfortable",
    "Cheap quality, fell apart within a week",
    "Boring novel, I gave up halfway",
    "Unhelpful staff who ignored my complaint",
    "Dreadful concert, the sound was horrible",
    "Laggy performance and an ugly design",
    "These headphones are bad, the sound is muffled",
    "Silly story with an annoying ending",
    "The teacher was confusing, useless course",
    "Very unhappy with the service, never again",
    "Gloomy atmosphere and bitter coffee",
    "Broken features, the app keeps freezing",
    "A depressing film that bored me to tears",
    "Slow shipping and the product is defective",
    "Uncomfortable shoes, terrible fit and ugly",
    "The game is tedious, buggy and poorly made",
    "Rude support, unprofessional and unhelpful",
    "Really disappointed, it stopped working",
    "A tiresome read with flat characters",
]


def load_data(csv_path=None):
    if csv_path:
        return pd.read_csv(csv_path)
    try:
        import nltk
        nltk.download("movie_reviews", quiet=True)
        from nltk.corpus import movie_reviews

        texts, labels = [], []
        for fid in movie_reviews.fileids():
            texts.append(movie_reviews.raw(fid))
            labels.append(1 if fid.startswith("pos") else 0)
        return pd.DataFrame({"text": texts, "label": labels})
    except Exception as e:
        print(f"Could not load NLTK dataset ({e}); using tiny built-in sample.")
        texts = POSITIVE + NEGATIVE
        labels = [1] * len(POSITIVE) + [0] * len(NEGATIVE)
        return pd.DataFrame({"text": texts, "label": labels})


# ---------------------------------------------------------------- preprocessing
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s']", " ", text)  # keep letters and apostrophes
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- model
def build_model():
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def train_and_evaluate(df):
    df = df.copy()
    df["clean"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    model = build_model()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(f"\nAccuracy: {accuracy_score(y_test, preds):.2%}")
    print("\nConfusion matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, preds))
    print("\nClassification report:")
    print(classification_report(y_test, preds, target_names=["negative", "positive"]))

    # Retrain on all data for the final predictor
    model.fit(df["clean"], df["label"])
    return model


def show_top_words(model, n=8):
    vec = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    words = vec.get_feature_names_out()
    coefs = clf.coef_[0]
    order = coefs.argsort()
    print("Most NEGATIVE words:", ", ".join(words[order[:n]]))
    print("Most POSITIVE words:", ", ".join(words[order[-n:][::-1]]))


def predict(model, text):
    clean = clean_text(text)
    prob = model.predict_proba([clean])[0]
    label = "POSITIVE" if prob[1] >= 0.5 else "NEGATIVE"
    return label, max(prob)


def main():
    csv_path = None
    if "--csv" in sys.argv:
        csv_path = sys.argv[sys.argv.index("--csv") + 1]

    df = load_data(csv_path)
    print(f"Loaded {len(df)} samples.")
    model = train_and_evaluate(df)

    print()
    show_top_words(model)

    print("\nType a sentence to analyze (or 'quit' to exit).")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit", "q"}:
            break
        if not text:
            continue
        label, conf = predict(model, text)
        print(f"  -> {label} ({conf:.0%} confident)")


if __name__ == "__main__":
    main()

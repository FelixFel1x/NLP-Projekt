import pandas as pd
import json
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
# Optional: Lemmatisierung
from nltk.stem import WordNetLemmatizer
# Optional: Stemming
# from nltk.stem import SnowballStemmer

# Stelle sicher, dass du diese einmalig installiert hast:
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Stopwörter definieren
stop_words = set(stopwords.words('english'))

# Wähle EINS von beiden (Lemmatizer oder Stemmer)
lemmatizer = WordNetLemmatizer()
# stemmer = SnowballStemmer('english')

# -------------------------------
# Funktion zur erweiterten Vorverarbeitung
# -------------------------------
def preprocess_text(text):
    # 1. Lowercase
    text = text.lower()
    # 2. Entferne HTML & URLs
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    # 3. Entferne Zahlen & Satzzeichen
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    # 4. Tokenisierung
    words = word_tokenize(text)
    # 5. Entferne Stopwörter
    words = [w for w in words if w not in stop_words]
    # 6. Lemmatisierung (oder: Stemming)
    words = [lemmatizer.lemmatize(w) for w in words]
    # words = [stemmer.stem(w) for w in words]  # falls du stemmst statt lemmatisierst
    # 7. Rückführung in Text
    return ' '.join(words)

# -------------------------------
# Daten laden (Books.jsonl)
# -------------------------------
def load_reviews(path, limit=None):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            data.append(json.loads(line))
            if limit and i >= limit:
                break
    return pd.DataFrame(data)

# -------------------------------
# Hauptlogik
# -------------------------------
df = load_reviews("data/Books.jsonl", limit=10000)

# Nur relevante Spalten extrahieren
df = df[['text', 'rating']].dropna()
df = df.rename(columns={'text': 'review', 'rating': 'label'})
df['label'] = df['label'].astype(int)

# Vorverarbeitung anwenden
df['review_clean'] = df['review'].apply(preprocess_text)

# Vorher-Nachher-Vergleich ausgeben
print(df[['review', 'review_clean']].sample(10))

import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Neue Sentiment-Spalte definieren
def label_sentiment(rating):
    if rating >= 4:
        return 'positive'
    elif rating <= 2:
        return 'negative'
    else:
        return 'neutral'

df['sentiment'] = df['label'].apply(label_sentiment)

# 📊 Verteilung der Sentiment-Klassen
plt.figure(figsize=(6, 4))
df['sentiment'].value_counts().sort_index().plot(
    kind='bar', color=['red', 'gray', 'green'])
plt.title("Verteilung der Sentiments")
plt.xlabel("Sentiment")
plt.ylabel("Anzahl Bewertungen")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# ☁️ Funktion für Wordcloud
def show_wordcloud(data, title):
    text = ' '.join(data)
    wordcloud = WordCloud(width=800, height=400,
                          background_color='white').generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# ☁️ Wordclouds für alle Klassen
for sentiment in ['positive', 'neutral', 'negative']:
    subset = df[df['sentiment'] == sentiment]['review_clean']
    show_wordcloud(subset, f'{sentiment.capitalize()} Reviews')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

# 1. Trainings- und Testdaten aufteilen
X_train, X_test, y_train, y_test = train_test_split(
    df['review_clean'], df['label'], test_size=0.2, random_state=42)

# 2. TF-IDF-Vektorisierung
vectorizer = TfidfVectorizer(max_features=10000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 3. Modelltraining mit Logistic Regression
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_vec, y_train)

# 4. Vorhersagen und Evaluation
y_pred = model.predict(X_test_vec)

print("\n===== Modellbewertung =====")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 5. Confusion Matrix als Heatmap
cm = confusion_matrix(y_test, y_pred, labels=[1, 2, 3, 4, 5])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[1,2,3,4,5], yticklabels=[1,2,3,4,5])
plt.xlabel('Vorhergesagt')
plt.ylabel('Tatsächlich')
plt.title('Confusion Matrix – Sterneklassifikation')
plt.show()

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# === Vergleichsmodell: Multinomial Naive Bayes ===

# 1. Modell erstellen und trainieren
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)

# 2. Vorhersage
y_pred_nb = nb_model.predict(X_test_vec)

# 3. Evaluation
print("\n===== Naive Bayes: Bewertung =====")
print("Accuracy:", round(accuracy_score(y_test, y_pred_nb), 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred_nb))

# 4. Confusion Matrix anzeigen
cm_nb = confusion_matrix(y_test, y_pred_nb, labels=[1,2,3,4,5])
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Greens', xticklabels=[1,2,3,4,5], yticklabels=[1,2,3,4,5])
plt.xlabel('Vorhergesagt')
plt.ylabel('Tatsächlich')
plt.title('Confusion Matrix – Naive Bayes')
plt.tight_layout()
plt.show()

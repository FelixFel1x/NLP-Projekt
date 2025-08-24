import pandas as pd
import json
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import seaborn as sns

# Stopwords & Lemmatisierer
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Textvorverarbeitung
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = word_tokenize(text)
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return ' '.join(words)

# Daten einlesen
def load_reviews(path, limit=None):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            data.append(json.loads(line))
            if limit and i >= limit:
                break
    return pd.DataFrame(data)

# Sentimentlabel
def label_sentiment(rating):
    if rating >= 4:
        return 'positive'
    elif rating <= 2:
        return 'negative'
    else:
        return 'neutral'

# Wordcloud
def show_wordcloud(data, title):
    text = ' '.join(data)
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# Confusion-Matrix anzeigen
def plot_confusion(y_true, y_pred, title, cmap):
    cm = confusion_matrix(y_true, y_pred, labels=[1,2,3,4,5])
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=[1,2,3,4,5], yticklabels=[1,2,3,4,5])
    plt.xlabel('Vorhergesagt')
    plt.ylabel('Tatsächlich')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# ------------------ Start ------------------ #

df = load_reviews("data/Books.jsonl", limit=100000)
df = df[['text', 'rating']].dropna()
df = df.rename(columns={'text': 'review', 'rating': 'label'})
df['label'] = df['label'].astype(int)
df['review_clean'] = df['review'].apply(preprocess_text)
df['sentiment'] = df['label'].apply(label_sentiment)

# Optional: Wordclouds anzeigen
for sentiment in ['positive', 'neutral', 'negative']:
    show_wordcloud(df[df['sentiment'] == sentiment]['review_clean'], f'{sentiment.capitalize()} Reviews')

# Aufteilen & Vektorisieren
X_train, X_test, y_train, y_test = train_test_split(df['review_clean'], df['label'], test_size=0.2, random_state=42)
vectorizer = TfidfVectorizer(max_features=20000, stop_words='english', ngram_range=(1,2), min_df=2)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ==================== Modell 1 ====================
print("\n===== Logistic Regression (balanced) =====")
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced', C=0.5)
lr_model.fit(X_train_vec, y_train)
y_pred_lr = lr_model.predict(X_test_vec)
print("Accuracy:", round(accuracy_score(y_test, y_pred_lr), 4))
print(classification_report(y_test, y_pred_lr))
plot_confusion(y_test, y_pred_lr, "Confusion Matrix – Logistic Regression", cmap='Blues')

# ==================== Modell 2 ====================
print("\n===== Multinomial Naive Bayes =====")
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
y_pred_nb = nb_model.predict(X_test_vec)
print("Accuracy:", round(accuracy_score(y_test, y_pred_nb), 4))
print(classification_report(y_test, y_pred_nb))
plot_confusion(y_test, y_pred_nb, "Confusion Matrix – Naive Bayes", cmap='Greens')

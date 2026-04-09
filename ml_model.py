import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('stopwords')
nltk.download('punkt')

def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stopwords.words('english') and w.isalnum()]
    return ' '.join(tokens)

df = pd.read_csv('dataset.csv')
df['text'] = df['text'].apply(preprocess)

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

models = {
    'LogisticRegression': LogisticRegression(random_state=42),
    'RandomForest': RandomForestClassifier(random_state=42),
    'SVM': SVC(probability=True, random_state=42)
}

accuracies = {}
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    accuracies[name] = acc
    print(f'{name} Accuracy: {acc:.4f}')
    joblib.dump(model, f'{name}.pkl')

joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')

# Find best model
best_model_name = max(accuracies, key=accuracies.get)
print(f'Best ML model: {best_model_name} with accuracy {accuracies[best_model_name]:.4f}')

joblib.dump(best_model_name, 'best_ml_model.pkl')
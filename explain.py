from lime.lime_text import LimeTextExplainer
import joblib

# Load the best ML model for LIME explanation
best_model_name = joblib.load('best_ml_model.pkl')
ml_model = joblib.load(f'{best_model_name}.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

def preprocess(text):
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stopwords.words('english') and w.isalnum()]
    return ' '.join(tokens)

def predictor(texts):
    texts_proc = [preprocess(text) for text in texts]
    X = vectorizer.transform(texts_proc)
    probs = ml_model.predict_proba(X)
    return probs

explainer = LimeTextExplainer(class_names=['Real', 'Fake'])
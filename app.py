from flask import Flask, request, jsonify, render_template
import joblib
from transformers import BertTokenizer, BertForSequenceClassification
import torch
from explain import predictor, explainer, preprocess

app = Flask(__name__)

# Load BERT model as the best model
bert_model = BertForSequenceClassification.from_pretrained('./bert_model')
bert_tokenizer = BertTokenizer.from_pretrained('./bert_model')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data['text']
    text_proc = preprocess(text)
    
    # Use BERT for prediction
    inputs = bert_tokenizer(text_proc, return_tensors='pt', truncation=True, padding=True, max_length=512)
    outputs = bert_model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred].item()
    label = 'FAKE' if pred == 1 else 'REAL'
    
    return jsonify({'prediction': label, 'confidence': confidence})

@app.route('/explain', methods=['POST'])
def explain_route():
    data = request.json
    text = data['text']
    text_proc = preprocess(text)
    
    exp = explainer.explain_instance(text_proc, predictor, num_features=10)
    explanation = exp.as_list()
    
    return jsonify({'explanation': explanation})

if __name__ == '__main__':
    app.run(debug=True)
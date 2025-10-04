from flask import Flask, request, jsonify
import joblib
from utils import clean_text

app = Flask(__name__)
model = joblib.load('models/lr_tfidf.joblib')

@app.route('/')
def home():
    return "<h2>Sentiment Demo</h2><p>POST /predict with JSON {'text': '...'} or visit /demo</p>"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')
    cleaned = clean_text(text)
    pred = model.predict([cleaned])[0]
    return jsonify({'label': int(pred)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)

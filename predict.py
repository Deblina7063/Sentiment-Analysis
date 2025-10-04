import joblib
from utils import clean_text

MODEL_DIR = 'models'

if __name__ == '__main__':
    model = joblib.load(MODEL_DIR + '/lr_tfidf.joblib')
    samples = [
        "This product is amazing, exceeded my expectations.",
        "Waste of money, it broke immediately."
    ]
    clean = [clean_text(s) for s in samples]
    preds = model.predict(clean)
    for s, p in zip(samples, preds):
        print(s)
        print('Predicted label:', p)
        print('---')

import os
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
import joblib

MODEL_DIR = 'models'
DATA_DIR = 'data'

if __name__ == '__main__':
    model = joblib.load(os.path.join(MODEL_DIR, 'lr_tfidf.joblib'))
    test = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
    preds = model.predict(test['text_clean'])
    print('Accuracy:', accuracy_score(test['label'], preds))
    print(classification_report(test['label'], preds))

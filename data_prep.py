import os
import pandas as pd
from sklearn.model_selection import train_test_split
from utils import clean_text

DATA_DIR = 'data'
os.makedirs(DATA_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, 'raw.csv')

if __name__ == '__main__':
    if os.path.exists(CSV_PATH):
        print('Loading local CSV...')
        df = pd.read_csv(CSV_PATH)
    else:
        print('No raw.csv found. Creating small example dataset...')
        df = pd.DataFrame({
            'text': [
                'I loved this product, it works great!',
                'Terrible. Completely useless and broke in a day.',
                'Best purchase I made this year, highly recommend.',
                'Not worth the money, absolutely disappointed.'
            ],
            'label': [1, 0, 1, 0]
        })

    df['text_clean'] = df['text'].astype(str).apply(clean_text)

    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    train.to_csv(os.path.join(DATA_DIR, 'train.csv'), index=False)
    test.to_csv(os.path.join(DATA_DIR, 'test.csv'), index=False)
    print('Saved train.csv and test.csv in data/')

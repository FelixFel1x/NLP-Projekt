import pandas as pd
import json

def load_reviews(path, limit=None):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            data.append(json.loads(line))
            if limit and i >= limit:
                break
    return pd.DataFrame(data)


# Beispiel: Books laden
books_df = load_reviews("data/Books.jsonl", limit=10000)
print(books_df.columns)
print(books_df.head(3))

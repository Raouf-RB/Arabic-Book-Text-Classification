import json
import os
import numpy as np
import pandas as pd
from scipy.sparse import save_npz, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from gensim.models import FastText


INPUT_FILE = "data/processed/student_4_preprocessed.jsonl"
OUTPUT_DIR = "data/vectorized"
MAX_FEATURES = 5000  # To avoid Curse of Dimensionality

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    df = pd.DataFrame(data)
    
    df = df[df['status'] == 'ok']
    train_df = df[df['split'] == 'train'].copy()
    test_df = df[df['split'] == 'test'].copy()
    
    return train_df, test_df


def vectorize_fasttext(train_df, test_df):
    """FastText (Sub-word embeddings) - UPGRADED"""
    print("  -> Training FastText (200 dimensions, 30 epochs)...")
    train_sentences = train_df['tokens'].tolist()
    
    # UPGRADE: Increased vector_size to 200 and epochs to 30
    ft_model = FastText(vector_size=200, window=5, min_count=1, workers=4, seed=42)
    ft_model.build_vocab(corpus_iterable=train_sentences)
    ft_model.train(corpus_iterable=train_sentences, total_examples=len(train_sentences), epochs=30)
    
    def get_doc_vector(tokens):
        if not tokens:
            return np.zeros(ft_model.vector_size)
        return np.mean([ft_model.wv[word] for word in tokens], axis=0)
    
    X_train_ft = np.array([get_doc_vector(tokens) for tokens in train_df['tokens']])
    X_test_ft = np.array([get_doc_vector(tokens) for tokens in test_df['tokens']])
    return X_train_ft, X_test_ft

def vectorize_hybrid(train_df, test_df, X_train_ft, X_test_ft):
    """Hybrid (TF-IDF + FastText) - UPGRADED"""
    print("  -> Creating Hybrid (TF-IDF Bigrams + FastText) features...")
    
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, min_df=2, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(train_df['text_clean'])
    X_test_tfidf = vectorizer.transform(test_df['text_clean'])
    
    # put TF-IDF and FastText side-by-side
    X_train_hybrid = hstack([X_train_tfidf, X_train_ft])
    X_test_hybrid = hstack([X_test_tfidf, X_test_ft])
    
    return X_train_hybrid, X_test_hybrid


def main():
    print("Loading preprocessed data...")
    train_df, test_df = load_data(INPUT_FILE)
    
    print(f"Train instances: {len(train_df)} | Test instances: {len(test_df)}")
    
    # Save Target Labels
    print("\nEncoding and saving target labels...")
    le = LabelEncoder()
    le.fit(pd.concat([train_df['theme'], test_df['theme']]))
    
    y_train = le.transform(train_df['theme'])
    y_test = le.transform(test_df['theme'])
    
    np.save(f"{OUTPUT_DIR}/y_train.npy", y_train)
    np.save(f"{OUTPUT_DIR}/y_test.npy", y_test)
    
    label_mapping = dict(zip(le.classes_, le.transform(le.classes_).tolist()))
    with open(f"{OUTPUT_DIR}/label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(label_mapping, f, ensure_ascii=False, indent=4)

    # FastText 
    print("\n[1/2] FastText Embeddings")
    X_train_ft, X_test_ft = vectorize_fasttext(train_df, test_df)
    np.save(f"{OUTPUT_DIR}/X_train_fasttext.npy", X_train_ft)
    np.save(f"{OUTPUT_DIR}/X_test_fasttext.npy", X_test_ft)
    print(f"      Shape: {X_train_ft.shape}")

    # Hybrid
    print("\n[2/2] Hybrid (TF-IDF + FastText)")
    X_train_hybrid, X_test_hybrid = vectorize_hybrid(train_df, test_df, X_train_ft, X_test_ft)
    save_npz(f"{OUTPUT_DIR}/X_train_hybrid.npz", X_train_hybrid)
    save_npz(f"{OUTPUT_DIR}/X_test_hybrid.npz", X_test_hybrid)
    print(f"      Shape: {X_train_hybrid.shape}")

    print(f"\n Vectorization complete! All files saved to '{OUTPUT_DIR}/'")

if __name__ == "__main__":
    main()
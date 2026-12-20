import json
import os
import numpy as np

def load_data(filepath):
   # Charge les données prétraitées et sépare selon le champ split
    X_train_tokens, X_test_tokens = [], []
    y_train, y_test = [], []

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            book = json.loads(line)
            
            # On ne garde que les livres qui ont assez de mots
            if book.get('status') != 'ok':
                continue
            
            tokens = book.get('tokens', [])
            theme = book.get('theme', '')
            split = book.get('split', '')

            if split == 'train':
                X_train_tokens.append(tokens)
                y_train.append(theme)
            elif split == 'test':
                X_test_tokens.append(tokens)
                y_test.append(theme)

    return X_train_tokens, X_test_tokens, y_train, y_test

def build_vocabulary(tokenized_docs):
    # Construit le vocabulaire (uniquement sur le Train)
    vocab = set()
    for tokens in tokenized_docs:
        for token in tokens:
            vocab.add(token)
    vocab = sorted(vocab)
    return {word: i for i, word in enumerate(vocab)}

def document_to_vector(tokens, word_to_index):
    vector = [0] * len(word_to_index)
    for token in tokens:
        if token in word_to_index:  # Ignore les mots hors vocabulaire (OOV)
            vector[word_to_index[token]] += 1
    return vector

def get_vectorized_data():
    # fonction pour appler le file du evaluate
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, '..', '..'))
    
    
    input_file = os.path.join(project_root, 'data', 'processed', 'books_preprocessed.jsonl')

    print(f"Chargement des données prétraitées : {input_file}")
    X_train_tokens, X_test_tokens, y_train, y_test = load_data(input_file)

    print(f"Livres d'entraînement (Train) : {len(X_train_tokens)}")
    print(f"Livres de test (Test)         : {len(X_test_tokens)}")

    if len(X_train_tokens) == 0 or len(X_test_tokens) == 0:
        print(" Erreur ! Pas assez de données pour faire la vectorisation.")
        return None, None, None, None

    # Construction du vocabulaire UNIQUEMENT sur le train
    word_to_index = build_vocabulary(X_train_tokens)
    print(f"Taille du vocabulaire         : {len(word_to_index)} mots")

    # Vectorisation
    X_train = [document_to_vector(tokens, word_to_index) for tokens in X_train_tokens]
    X_test = [document_to_vector(tokens, word_to_index) for tokens in X_test_tokens]

    # Calcul du taux d'OOV 
    total_words_test = sum(len(doc) for doc in X_test_tokens)
    mots_inconnus = sum(1 for doc in X_test_tokens for mot in doc if mot not in word_to_index)
    if total_words_test > 0:
        print(f"Taux d'OOV sur le Test        : {(mots_inconnus/total_words_test)*100:.2f}%")

    # Conversion en numpy pour scikit-learn
    return np.array(X_train), np.array(X_test), y_train, y_test
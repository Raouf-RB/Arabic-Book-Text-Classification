import argparse
import json
import os

import numpy as np
from gensim.models import Word2Vec

INPUT = "data/processed/student_3_preprocessed.jsonl"
SEED = 42
VECTOR_SIZE = 100
WINDOW = 5
MIN_COUNT = 1
EPOCHS = 30
SG = 1  # valeur par défaut : 1 = Skip-gram , 0 = CBOW
WORKERS = 1  # reproductibilité

# nom de l'architecture  (valeur de sg, dossier de sortie)
ARCHITECTURES = {
    "skipgram": (1, "data/processed/word2vec"),
    "cbow": (0, "data/processed/word2vec_cbow"),
}


def charger_corpus(path=INPUT):
    documents = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                doc = json.loads(line)
                if doc.get("status") == "ok":
                    documents.append(doc)
    if not documents:
        raise ValueError("Aucun document utilisable (status='ok'). Vérifiez le prétraitement.")
    return documents


def separer_train_test(docs):
    train = [doc for doc in docs if doc["split"] == "train"]
    test = [doc for doc in docs if doc["split"] == "test"]
    if not train or not test:
        raise ValueError("Train ou test vide. Il faut suffisamment de livres dans chaque thème.")
    return train, test


def entrainer_word2vec(tokens_train, sg=SG):
    sentences = [tokens for tokens in tokens_train if tokens]
    if not sentences:
        raise ValueError("Aucune phrase/document non vide pour entraîner Word2Vec.")
    model = Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        workers=WORKERS,
        sg=sg,
        seed=SEED,
        epochs=EPOCHS,
    )
    return model


def representer_document(tokens, model):
    if not tokens:
        return np.zeros(VECTOR_SIZE, dtype=np.float32), 1.0, 0, 0

    vectors = [model.wv[token] for token in tokens if token in model.wv]
    known_count = len(vectors)
    oov_count = len(tokens) - known_count
    oov_rate = oov_count / len(tokens)

    if not vectors:
        return np.zeros(VECTOR_SIZE, dtype=np.float32), oov_rate, known_count, oov_count

    vector = np.mean(vectors, axis=0).astype(np.float32)
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector, oov_rate, known_count, oov_count


def vectoriser(tokens_train, tokens_test, sg=SG):
    model = entrainer_word2vec(tokens_train, sg=sg)
    train_results = [representer_document(tokens, model) for tokens in tokens_train]
    test_results = [representer_document(tokens, model) for tokens in tokens_test]

    X_train = np.vstack([item[0] for item in train_results])
    X_test = np.vstack([item[0] for item in test_results])
    stats = {
        "train_oov_rate_mean": float(np.mean([item[1] for item in train_results])),
        "test_oov_rate_mean": float(np.mean([item[1] for item in test_results])),
        "train_oov_tokens": int(sum(item[3] for item in train_results)),
        "test_oov_tokens": int(sum(item[3] for item in test_results)),
        "train_total_tokens": int(sum(len(tokens) for tokens in tokens_train)),
        "test_total_tokens": int(sum(len(tokens) for tokens in tokens_test)),
        "vocabulary_size": len(model.wv),
    }
    return X_train, X_test, model, stats


def executer(nom, sg, out_dir, input_path):
    docs = charger_corpus(input_path)
    train, test = separer_train_test(docs)
    tokens_train = [doc["tokens"] for doc in train]
    tokens_test = [doc["tokens"] for doc in test]

    print(f"\n=== {nom} (sg={sg}) ===")
    print(f"Documents : {len(docs)} | train : {len(train)} | test : {len(test)}")
    X_train, X_test, model, stats = vectoriser(tokens_train, tokens_test, sg=sg)
    print(f"Word2Vec : {len(model.wv)} mots dans le vocabulaire | dimension : {VECTOR_SIZE}")
    print(f"X_train : {X_train.shape} | X_test : {X_test.shape}")
    print(f"Taux OOV moyen train : {stats['train_oov_rate_mean']:.2%}")
    print(f"Taux OOV moyen test  : {stats['test_oov_rate_mean']:.2%}")

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "X_train.npy"), X_train)
    np.save(os.path.join(out_dir, "X_test.npy"), X_test)
    model.save(os.path.join(out_dir, "word2vec.model"))

    with open(os.path.join(out_dir, "documents.json"), "w", encoding="utf-8") as file:
        json.dump({
            "train": [{"id": doc["id"], "theme": doc["theme"]} for doc in train],
            "test": [{"id": doc["id"], "theme": doc["theme"]} for doc in test],
        }, file, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "config_and_oov.json"), "w", encoding="utf-8") as file:
        json.dump({
            "representation": "Word2Vec mean pooling",
            "architecture": nom,
            "vector_size": VECTOR_SIZE,
            "window": WINDOW,
            "min_count": MIN_COUNT,
            "sg": sg,
            "epochs": EPOCHS,
            "seed": SEED,
            "normalization": "L2",
            **stats,
        }, file, ensure_ascii=False, indent=2)
    print(f"Fichiers Word2Vec écrits dans {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Vectorisation Word2Vec (Skip-gram et/ou CBOW).")
    parser.add_argument("--arch", choices=["skipgram", "cbow", "both"], default="both",
                        help="architecture à exécuter (défaut : both)")
    parser.add_argument("--input", default=INPUT, help="fichier JSONL prétraité")
    args = parser.parse_args()

    noms = list(ARCHITECTURES) if args.arch == "both" else [args.arch]
    for nom in noms:
        sg, out_dir = ARCHITECTURES[nom]
        executer(nom, sg, out_dir, args.input)


if __name__ == "__main__":
    main()
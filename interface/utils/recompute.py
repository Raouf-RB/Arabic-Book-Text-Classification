"""Réévaluation en LECTURE SEULE des étudiants 1 et 4 dont les métriques n'ont pas été sauvegardées.

Principe : on réutilise les données/vecteurs déjà produits par chaque étudiant, on applique
exactement les mêmes classifieurs et paramètres que leurs scripts d'évaluation, et on stocke le
résultat dans interface/cache/ (jamais dans leurs dépôts). Les résultats sont marqués « recalculé ».

Aucun code d'étudiant n'est importé ni modifié.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CLASSIFIER_NAMES = ["SVM", "Decision Tree", "Random Forest", "KNN", "Logistic Regression"]


def make_models():
    """Mêmes classifieurs / paramètres que S1 (evaluate.py) et S4 (model.py)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    return {
        "SVM": SVC(kernel="linear", random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }


def _metrics(y_true, y_pred, labels, average):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    kw = dict(zero_division=0)
    if average == "binary":
        kw.update(average="binary", pos_label=labels[1])
    else:
        kw.update(average="weighted")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **kw)),
        "recall": float(recall_score(y_true, y_pred, **kw)),
        "f1": float(f1_score(y_true, y_pred, **kw)),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


# ----------------------------------------------------------------------------------------------
# Étudiant 1 : Word Count (comptage manuel, vocabulaire construit sur le train uniquement)
# ----------------------------------------------------------------------------------------------
def recompute_student1(repo: Path) -> dict:
    from collections import Counter

    path = repo / "data" / "processed" / "books_preprocessed.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("status", "ok") == "ok"]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]

    vocab = sorted({t for r in train for t in r["tokens"]})
    idx = {w: i for i, w in enumerate(vocab)}

    def vec(tokens):
        v = np.zeros(len(vocab), dtype=np.float64)
        for w, c in Counter(tokens).items():
            j = idx.get(w)
            if j is not None:
                v[j] = c
        return v

    Xtr = np.vstack([vec(r["tokens"]) for r in train])
    Xte = np.vstack([vec(r["tokens"]) for r in test])
    ytr = [r["theme"] for r in train]
    yte = [r["theme"] for r in test]
    labels = sorted(set(ytr))                      # [detective_fiction, novels] ; positif = novels

    n_tok = sum(len(r["tokens"]) for r in test)
    oov_tok = sum(1 for r in test for t in r["tokens"] if t not in idx)
    oov_doc = [sum(1 for t in r["tokens"] if t not in idx) / max(1, len(r["tokens"])) for r in test]

    out = {"labels": labels, "positive": labels[1], "average": "binary",
           "n_train": len(train), "n_test": len(test), "n_features": len(vocab),
           "vocabulary_size": len(vocab),
           "oov_token_rate": oov_tok / max(1, n_tok), "oov_doc_mean": float(np.mean(oov_doc)),
           "oov_tokens": int(oov_tok), "test_tokens": int(n_tok), "models": {}}
    for name, m in make_models().items():
        m.fit(Xtr, ytr)
        out["models"][name] = _metrics(yte, m.predict(Xte), labels, "binary")
    return out


# ----------------------------------------------------------------------------------------------
# Étudiant 4 : FastText seul et Hybride (TF-IDF bigrammes + FastText), vecteurs déjà sauvegardés
# ----------------------------------------------------------------------------------------------
def recompute_student4(repo: Path) -> dict:
    from scipy.sparse import load_npz

    d = repo / "data" / "vectorized"
    ytr = np.load(d / "y_train.npy", allow_pickle=True)
    yte = np.load(d / "y_test.npy", allow_pickle=True)
    mapping = json.load(open(d / "label_mapping.json", encoding="utf-8"))
    inv = {v: k for k, v in mapping.items()}
    labels_int = sorted(inv)
    labels = [inv[i] for i in labels_int]

    reps = {
        "fasttext": (np.load(d / "X_train_fasttext.npy"), np.load(d / "X_test_fasttext.npy")),
        "hybrid": (load_npz(d / "X_train_hybrid.npz"), load_npz(d / "X_test_hybrid.npz")),
    }
    out = {"labels": labels, "average": "weighted", "n_train": int(len(ytr)), "n_test": int(len(yte)),
           "representations": {}}
    for key, (Xtr, Xte) in reps.items():
        res = {"n_features": int(Xtr.shape[1]), "models": {}}
        for name, m in make_models().items():
            m.fit(Xtr, ytr)
            res["models"][name] = _metrics(yte, m.predict(Xte), labels_int, "weighted")
        out["representations"][key] = res
    return out

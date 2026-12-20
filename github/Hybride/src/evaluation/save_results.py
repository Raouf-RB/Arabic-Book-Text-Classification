"""Sauvegarde les résultats de l'étudiant 4 (FastText et hybride) dans results/student_4_results.csv.

Mêmes vecteurs, mêmes classifieurs et mêmes paramètres que model.py. Ce script ne change rien à
model.py : il écrit seulement un CSV (avec en plus la matrice de confusion de chaque modèle).

Lancer depuis la racine du dépôt :
    python src/evaluation/save_results.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
VEC = os.path.join(ROOT, 'data', 'vectorized')


def main():
    y_train = np.load(os.path.join(VEC, 'y_train.npy'), allow_pickle=True)
    y_test = np.load(os.path.join(VEC, 'y_test.npy'), allow_pickle=True)
    with open(os.path.join(VEC, 'label_mapping.json'), encoding='utf-8') as f:
        mapping = json.load(f)                       # nom de classe -> entier
    inverse = {v: k for k, v in mapping.items()}
    label_ids = sorted(inverse)
    label_names = [inverse[i] for i in label_ids]

    representations = {
        "fasttext": (np.load(os.path.join(VEC, 'X_train_fasttext.npy')),
                     np.load(os.path.join(VEC, 'X_test_fasttext.npy'))),
        "hybrid": (load_npz(os.path.join(VEC, 'X_train_hybrid.npz')).tocsr(),
                   load_npz(os.path.join(VEC, 'X_test_hybrid.npz')).tocsr()),
    }

    rows = []
    for rep, (X_train, X_test) in representations.items():
        models = {
            "SVM": SVC(kernel='linear', random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        }
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            kw = dict(average='weighted', zero_division=0)
            rows.append({
                "representation": rep,
                "classifier": name,
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "precision": round(precision_score(y_test, y_pred, **kw), 4),
                "recall": round(recall_score(y_test, y_pred, **kw), 4),
                "f1": round(f1_score(y_test, y_pred, **kw), 4),
                "average": "weighted",
                "positive_class": "",
                "labels": "|".join(label_names),
                "confusion": json.dumps(confusion_matrix(y_test, y_pred, labels=label_ids).tolist()),
                "n_train": len(y_train),
                "n_test": len(y_test),
                "n_features": X_train.shape[1],
                "cv_accuracy_mean": "",
                "cv_accuracy_std": "",
            })
            print(f"{rep:9s} {name:20s} | accuracy {rows[-1]['accuracy']:.4f} | F1 {rows[-1]['f1']:.4f}")

    out_dir = os.path.join(ROOT, 'results')
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'student_4_results.csv')
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"\nRésultats sauvegardés dans : {path}")


if __name__ == "__main__":
    main()

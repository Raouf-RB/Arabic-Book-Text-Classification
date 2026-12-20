"""Sauvegarde les résultats de l'étudiant 1 (Word Count) dans results/student_1_results.csv.

Mêmes données, même découpage train/test, mêmes classifieurs et mêmes paramètres que evaluate.py
et evaluate_kfold.py. Ce script ne change rien à ces fichiers : il écrit seulement un CSV.

Lancer depuis la racine du dépôt :
    python src/evaluations/save_results.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'vectorization')))
from vectorizer import get_vectorized_data


def main():
    X_train, X_test, y_train, y_test = get_vectorized_data()
    if X_train is None:
        return

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    out_dir = os.path.join(project_root, 'results')
    os.makedirs(out_dir, exist_ok=True)

    models = {
        "SVM": SVC(kernel='linear', random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }

    labels = list(np.unique(y_train))      # ordre alphabétique ; la classe positive est la 2e
    positive = labels[1]
    rows = []
    for name, model in models.items():
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        kw = dict(average='binary', pos_label=positive, zero_division=0)
        rows.append({
            "representation": "wordcount",
            "classifier": name,
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, **kw), 4),
            "recall": round(recall_score(y_test, y_pred, **kw), 4),
            "f1": round(f1_score(y_test, y_pred, **kw), 4),
            "average": "binary",
            "positive_class": positive,
            "labels": "|".join(labels),
            "confusion": json.dumps(confusion_matrix(y_test, y_pred, labels=labels).tolist()),
            "n_train": len(y_train),
            "n_test": len(y_test),
            "n_features": X_train.shape[1],
            "cv_accuracy_mean": round(cv.mean(), 4),
            "cv_accuracy_std": round(cv.std(), 4),
        })
        print(f"{name:20s} | accuracy test {rows[-1]['accuracy']:.4f} | F1 {rows[-1]['f1']:.4f}")

    path = os.path.join(out_dir, 'student_1_results.csv')
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"\nRésultats sauvegardés dans : {path}")


if __name__ == "__main__":
    main()

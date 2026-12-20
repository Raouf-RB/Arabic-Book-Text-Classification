import argparse
import csv
import os
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.vectorization.vectorize_word2vec import ARCHITECTURES, charger_corpus, separer_train_test, vectoriser

INPUT = "data/processed/student_3_preprocessed.jsonl"
OUT_DIR = "results"
SEED = 42
N_SPLITS = 5  # nombre de folds de la validation croisée
STUDENT_ID = "student_3"
REPRESENTATION = "word2vec"
METRIQUES = ["accuracy", "precision", "recall", "f1"]
ARCH_LABELS = {"skipgram": "Skip-gram", "cbow": "CBOW"}


def nom_representation(arch):
    return REPRESENTATION if arch == "skipgram" else f"{REPRESENTATION}_{arch}"


def creer_modeles():
    return {
        "SVM": LinearSVC(C=1.0, max_iter=10000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"),
        "Logistic Regression": LogisticRegression(C=10.0, max_iter=1000, random_state=SEED),
    }


def matrice_confusion(y_true, y_pred, labels):
    matrix = [[0, 0], [0, 0]]
    for true_label, predicted_label in zip(y_true, y_pred):
        matrix[labels.index(true_label)][labels.index(predicted_label)] += 1
    return matrix


def calculer_metriques(y_true, y_pred, matrix, positive_label):
    total = sum(sum(row) for row in matrix)
    accuracy = (matrix[0][0] + matrix[1][1]) / total if total else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
    }


def entrainer_et_tester(train, test, labels, sg, representation, verbose=True):
    X_train, X_test, embedding_model, stats = vectoriser(
        [doc["tokens"] for doc in train],
        [doc["tokens"] for doc in test],
        sg=sg,
    )
    y_train = [doc["theme"] for doc in train]
    y_test = [doc["theme"] for doc in test]
    positive_label = labels[1]
    results = []

    for name, classifier in creer_modeles().items():
        start = time.perf_counter()
        classifier.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start

        start = time.perf_counter()
        predictions = list(classifier.predict(X_test))
        predict_seconds = time.perf_counter() - start

        matrix = matrice_confusion(y_test, predictions, labels)
        row = {
            "model": name,
            "representation": representation,
            "student_id": STUDENT_ID,
            "positive_class": positive_label,
        }
        row.update(calculer_metriques(y_test, predictions, matrix, positive_label))
        row.update({
            "train_time_s": train_seconds,
            "predict_time_s": predict_seconds,
            "n_train": len(train),
            "n_test": len(test),
            "n_features": X_train.shape[1],
            "vocabulary_size": len(embedding_model.wv),
            "test_oov_rate_mean": stats["test_oov_rate_mean"],
            "confusion": matrix,
            "y_pred": predictions,
        })
        results.append(row)
        if verbose:
            print(
                f"{name:<20} accuracy={row['accuracy']:.3f}  F1={row['f1']:.3f}  "
                f"train={train_seconds:.2f}s  predict={predict_seconds:.3f}s"
            )
    return results, X_train.shape[1]


def validation_croisee(train, labels, sg, representation, n_splits=N_SPLITS):
    y = [doc["theme"] for doc in train]
    n_splits = min(n_splits, min(Counter(y).values()))   # au moins 1 livre par thème et par fold
    if n_splits < 2:
        raise ValueError("Pas assez de livres par thème pour une validation croisée.")
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    folds = []
    for fold, (idx_train, idx_val) in enumerate(kfold.split(np.zeros(len(train)), y), start=1):
        fold_train = [train[i] for i in idx_train]
        fold_val = [train[i] for i in idx_val]
        results, _ = entrainer_et_tester(fold_train, fold_val, labels, sg, representation, verbose=False)
        folds.append({"fold": fold, "val_docs": fold_val, "results": results})
        resume = "  ".join(f"{r['model']}={r['accuracy']:.2f}" for r in results)
        print(f"Fold {fold}/{n_splits} (train {len(fold_train)} / val {len(fold_val)}) accuracy : {resume}")
    return folds


def resumer_cv(folds):
    summary = []
    for index, name in enumerate(row["model"] for row in folds[0]["results"]):
        rows = [fold["results"][index] for fold in folds]
        item = {"model": name, "n_folds": len(folds)}
        for metric in METRIQUES:
            values = [row[metric] for row in rows]
            item[f"{metric}_mean"] = float(np.mean(values))
            item[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        item["train_time_s_mean"] = float(np.mean([row["train_time_s"] for row in rows]))
        item["confusion"] = np.sum([row["confusion"] for row in rows], axis=0).tolist()
        summary.append(item)
    return summary


def graphique_metriques(model_names, values, title, filename, errors=None):
    plt.figure(figsize=(11, 5))
    width = 0.2
    for index, (metric_name, scores) in enumerate(values.items()):
        positions = [j + (index - 1.5) * width for j in range(len(model_names))]
        yerr = errors[metric_name] if errors else None
        plt.bar(positions, scores, width, label=metric_name, yerr=yerr, capsize=3)
    plt.xticks(range(len(model_names)), model_names)
    plt.ylim(0, 1.1)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    plt.grid(axis="y", alpha=0.3)
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()


def graphique_confusions(matrices, labels, filename):
    plt.figure(figsize=(12, 7))
    for index, (name, matrix) in enumerate(matrices.items()):
        plt.subplot(2, 3, index + 1)
        plt.imshow(matrix, cmap="Blues")
        maximum = max(max(row) for row in matrix)
        for row_index in range(2):
            for column_index in range(2):
                color = "white" if matrix[row_index][column_index] > maximum / 2 else "black"
                plt.text(column_index, row_index, str(matrix[row_index][column_index]),
                         ha="center", va="center", fontsize=13, color=color)
        plt.xticks(range(2), labels, rotation=30)
        plt.yticks(range(2), labels)
        plt.xlabel("Thème prédit")
        plt.ylabel("Thème réel")
        plt.title(name)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def donnees_graphique(rows):
    names = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1"}
    return {name: [row[key] for row in rows] for name, key in names.items()}


def ecrire_csv(filename, rows, columns):
    with open(filename, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([
                round(row[column], 4) if isinstance(row[column], (float, np.floating)) else row[column]
                for column in columns
            ])


def sauvegarder_resultats(rows, test_docs, labels, tag, representation, arch_label):
    os.makedirs(os.path.join(OUT_DIR, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    table = lambda name: os.path.join(OUT_DIR, "tables", f"{STUDENT_ID}_{representation}_{tag}_{name}")
    figure = lambda name: os.path.join(OUT_DIR, "figures", f"{STUDENT_ID}_{representation}_{tag}_{name}")

    model_names = [row["model"] for row in rows]
    columns = ["model", "representation", "student_id", "positive_class"] + METRIQUES + [
        "train_time_s", "predict_time_s", "n_train", "n_test", "n_features",
        "vocabulary_size", "test_oov_rate_mean",
    ]
    ecrire_csv(table("results.csv"), rows, columns)

    with open(table("predictions.csv"), "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "y_true"] + model_names)
        for index, doc in enumerate(test_docs):
            writer.writerow([doc["id"], doc["theme"]] + [row["y_pred"][index] for row in rows])

    n_features = rows[0]["n_features"] if rows else 0
    graphique_metriques(
        model_names,
        donnees_graphique(rows),
        f"Word2Vec {arch_label}, {tag} ({len(test_docs)} livres de test, {n_features} dimensions)",
        figure("comparison_metrics.png"),
    )
    graphique_confusions(
        {row["model"]: row["confusion"] for row in rows}, labels,
        figure("confusion_matrices.png"),
    )


def sauvegarder_cv(folds, summary, labels, representation, arch_label):
    os.makedirs(os.path.join(OUT_DIR, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    table = lambda name: os.path.join(OUT_DIR, "tables", f"{STUDENT_ID}_{representation}_cv_{name}")
    figure = lambda name: os.path.join(OUT_DIR, "figures", f"{STUDENT_ID}_{representation}_cv_{name}")
    model_names = [item["model"] for item in summary]

    
    colonnes = ["model", "fold", "n_train", "n_test"] + METRIQUES + ["train_time_s", "predict_time_s",
                                                                    "vocabulary_size", "test_oov_rate_mean"]
    lignes = [{**row, "fold": fold["fold"]} for fold in folds for row in fold["results"]]
    ecrire_csv(table("folds.csv"), lignes, colonnes)

    # moyenne ± écart-type
    colonnes = ["model", "n_folds"] + [f"{m}_{s}" for m in METRIQUES for s in ("mean", "std")] + ["train_time_s_mean"]
    ecrire_csv(table("summary.csv"), summary, colonnes)

    # prédictions hors-pli : chaque livre du train est prédit une fois, par un modèle qui ne l'a pas vu
    with open(table("predictions.csv"), "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "fold", "y_true"] + model_names)
        for fold in folds:
            for index, doc in enumerate(fold["val_docs"]):
                writer.writerow([doc["id"], fold["fold"], doc["theme"]]
                                + [row["y_pred"][index] for row in fold["results"]])

    graphique_metriques(
        model_names,
        {name: [item[f"{key}_mean"] for item in summary]
         for name, key in {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1"}.items()},
        f"Word2Vec {arch_label}, validation croisée {len(folds)} folds (moyenne ± écart-type)",
        figure("comparison_metrics.png"),
        errors={name: [item[f"{key}_std"] for item in summary]
                for name, key in {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "F1": "f1"}.items()},
    )
    graphique_confusions({item["model"]: item["confusion"] for item in summary}, labels,
                         figure("confusion_matrices.png"))


def evaluer_architecture(arch, train, test, labels):
    sg = ARCHITECTURES[arch][0]
    arch_label = ARCH_LABELS[arch]
    representation = nom_representation(arch)
    print(f"\n{'#' * 64}\n# Word2Vec {arch_label} (sg={sg}) -> fichiers : {STUDENT_ID}_{representation}_*\n{'#' * 64}")

    print("\n=== A. Train / test ===")
    test_results, _ = entrainer_et_tester(train, test, labels, sg, representation)
    sauvegarder_resultats(test_results, test, labels, "test", representation, arch_label)

    print(f"\n=== B. Validation croisée stratifiée sur le train ({N_SPLITS} folds, Word2Vec ré-entraîné à chaque fold) ===")
    folds = validation_croisee(train, labels, sg, representation)
    summary = resumer_cv(folds)
    print(f"\n{'Modèle':<20} {'Accuracy':>16} {'F1':>16}")
    for item in summary:
        print(f"{item['model']:<20} {item['accuracy_mean']:.3f} ± {item['accuracy_std']:.3f}   "
              f"{item['f1_mean']:.3f} ± {item['f1_std']:.3f}")
    sauvegarder_cv(folds, summary, labels, representation, arch_label)


def main():
    parser = argparse.ArgumentParser(description="Évaluation des classifieurs sur les vecteurs Word2Vec.")
    parser.add_argument("--arch", choices=["skipgram", "cbow", "both"], default="both",
                        help="architecture Word2Vec à évaluer (défaut : both)")
    args = parser.parse_args()

    docs = charger_corpus(INPUT)
    train, test = separer_train_test(docs)
    labels = sorted({doc["theme"] for doc in docs})
    if len(labels) != 2:
        raise ValueError(f"Ce script attend exactement deux thèmes, trouvés : {labels}")

    print(f"{len(docs)} documents : train {len(train)} / test {len(test)} | thèmes : {labels}")
    print(f"Classe positive pour Precision / Recall / F1 : {labels[1]}")

    for arch in (list(ARCHITECTURES) if args.arch == "both" else [args.arch]):
        evaluer_architecture(arch, train, test, labels)

    print(f"\nRésultats sauvegardés dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
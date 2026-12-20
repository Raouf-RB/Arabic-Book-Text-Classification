import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES = "results/tables"
FIGURES = "results/figures"
FICHIERS = { 
    "Skip-gram": "student_3_word2vec",
    "CBOW": "student_3_word2vec_cbow",
}
COULEURS = {"Skip-gram": "#184070", "CBOW": "#d98f2b"}


def lire(prefixe, suffixe):
    chemin = os.path.join(TABLES, f"{prefixe}_{suffixe}.csv")
    if not os.path.exists(chemin):
        raise FileNotFoundError(f"{chemin} introuvable. Lancez d'abord : python -m src.evaluation.evaluate_word2vec")
    return pd.read_csv(chemin).set_index("model")


def afficher_resultats(comp, modeles):

    lignes = modeles + ["Moyenne des 5 modèles"]
    data = comp.loc[lignes]

    def pct(value):
        return f"{value * 100:.2f}%"

    def diff(value):
        return f"{value * 100:+.2f} pp"

    WIDTH = 105

    def titre(text):
        print("\n" + "=" * WIDTH)
        print(text.center(WIDTH))
        print("=" * WIDTH)

    def afficher_tableau(text, dataframe):
        titre(text)
        print(dataframe.to_string(index=False, justify="center"))
        print("-" * WIDTH)

    # 1. TEST RESULTS
    test_view = pd.DataFrame({
        "Classifier": lignes,
        "SG Acc": [
            pct(v) for v in data["test_acc_Skip-gram"]
        ],
        "SG F1": [
            pct(v) for v in data["test_f1_Skip-gram"]
        ],
        "CBOW Acc": [
            pct(v) for v in data["test_acc_CBOW"]
        ],
        "CBOW F1": [
            pct(v) for v in data["test_f1_CBOW"]
        ],
    })

    afficher_tableau(
        "1. TEST RESULTS - 16 BOOKS",
        test_view
    )

    # 2. CROSS-VALIDATION RESULTS

    cv_view = pd.DataFrame({
        "Classifier": lignes,

        "SG Acc (Mean +/- Std)": [
            f"{m * 100:.2f} +/- {s * 100:.2f}%"
            for m, s in zip(
                data["cv_acc_Skip-gram"],
                data["cv_acc_std_Skip-gram"]
            )
        ],

        "SG F1 (Mean +/- Std)": [
            f"{m * 100:.2f} +/- {s * 100:.2f}%"
            for m, s in zip(
                data["cv_f1_Skip-gram"],
                data["cv_f1_std_Skip-gram"]
            )
        ],

        "CBOW Acc (Mean +/- Std)": [
            f"{m * 100:.2f} +/- {s * 100:.2f}%"
            for m, s in zip(
                data["cv_acc_CBOW"],
                data["cv_acc_std_CBOW"]
            )
        ],

        "CBOW F1 (Mean +/- Std)": [
            f"{m * 100:.2f} +/- {s * 100:.2f}%"
            for m, s in zip(
                data["cv_f1_CBOW"],
                data["cv_f1_std_CBOW"]
            )
],
    })

    afficher_tableau(
        "2. CROSS-VALIDATION RESULTS - 5 FOLDS",
        cv_view
    )


    # 3. ARCHITECTURE DIFFERENCES


    diff_view = pd.DataFrame({
        "Classifier": lignes,

        "Test Acc.": [
            diff(v) for v in data["test_acc_diff(CBOW-SG)"]
        ],

        "Test F1": [
            diff(v) for v in data["test_f1_diff(CBOW-SG)"]
        ],

        "CV Acc.": [
            diff(v) for v in data["cv_acc_diff(CBOW-SG)"]
        ],

        "CV F1": [
            diff(v) for v in data["cv_f1_diff(CBOW-SG)"]
        ],
    })

    afficher_tableau(
        "3. ARCHITECTURE DIFFERENCES (CBOW - SKIP-GRAM)",
        diff_view
    )

    print("\nInterpretation:")
    print("  Positive (+) = CBOW performs better")
    print("  Negative (-) = Skip-gram performs better")
    print("  pp = Percentage points")


def main():
    test = {a: lire(p, "test_results") for a, p in FICHIERS.items()}
    cv = {a: lire(p, "cv_summary") for a, p in FICHIERS.items()}
    modeles = list(test["Skip-gram"].index)

    comp = pd.DataFrame(index=modeles)
    for a in FICHIERS:
        comp[f"test_acc_{a}"] = test[a]["accuracy"]
        comp[f"test_f1_{a}"] = test[a]["f1"]
        comp[f"cv_acc_{a}"] = cv[a]["accuracy_mean"]
        comp[f"cv_acc_std_{a}"] = cv[a]["accuracy_std"]
        comp[f"cv_f1_{a}"] = cv[a]["f1_mean"]
        comp[f"cv_f1_std_{a}"] = cv[a]["f1_std"]
    comp.loc["Moyenne des 5 modèles"] = comp.mean()
    for base in ("test_acc", "test_f1", "cv_acc", "cv_f1"):
        comp[f"{base}_diff(CBOW-SG)"] = comp[f"{base}_CBOW"] - comp[f"{base}_Skip-gram"]

    os.makedirs(FIGURES, exist_ok=True)
    comp.round(4).to_csv(os.path.join(TABLES, "student_3_word2vec_skipgram_vs_cbow.csv"))

    x = np.arange(len(modeles))
    w = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    panneaux = [("Test : accuracy", "test_acc", None), ("Test : F1", "test_f1", None),
                ("Validation croisée : accuracy", "cv_acc", "cv_acc_std")]
    for ax, (titre, col, err) in zip(axes, panneaux):
        for k, a in enumerate(FICHIERS):
            yerr = comp.loc[modeles, f"{err}_{a}"].values if err else None
            ax.bar(x + (k - 0.5) * w, comp.loc[modeles, f"{col}_{a}"].values, w, yerr=yerr,
                   capsize=3, label=a, color=COULEURS[a])
        ax.set_title(titre)
        ax.set_xticks(x)
        ax.set_xticklabels(modeles, rotation=25, ha="right")
        ax.set_ylim(0, 1.1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "student_3_word2vec_skipgram_vs_cbow.png"), dpi=200)
    plt.close(fig)

   # Display organized results
    afficher_resultats(comp, modeles)

    # Saved files
    print("\nResults saved successfully:")
    print(f"Table  : {TABLES}/student_3_word2vec_skipgram_vs_cbow.csv")
    print(f"Figure : {FIGURES}/student_3_word2vec_skipgram_vs_cbow.png")


if __name__ == "__main__":
    main()
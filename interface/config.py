"""Configuration centrale de l'interface.

Tout est en lecture seule vis-à-vis des dépôts des étudiants : l'interface
n'écrit que dans le dossier interface/cache/.
"""
from __future__ import annotations

import os
from pathlib import Path

INTERFACE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = INTERFACE_DIR.parent          # dossier qui contient interface/ et github/
CACHE_DIR = INTERFACE_DIR / "cache"
ASSETS_DIR = INTERFACE_DIR / "assets"


def _first_existing(*candidates: Path) -> Path:
    """Premier dossier existant ; sinon le premier candidat (signalé « absent » plus tard)."""
    for c in candidates:
        if c and c.exists():
            return c
    return candidates[0]


def _env(name: str) -> Path | None:
    v = os.environ.get(name)
    return Path(v) if v else None


GITHUB_DIR = PROJECT_ROOT / "github"

# Emplacement de chaque dépôt (surchargeable par variable d'environnement).
REPOS = {
    1: _first_existing(_env("NLP_S1_DIR"), GITHUB_DIR / "Word_Count"),
    2: _first_existing(_env("NLP_S2_DIR"), GITHUB_DIR / "TF-IDF"),
    3: _first_existing(_env("NLP_S3_DIR"), GITHUB_DIR / "Word2Vec"),
    4: _first_existing(_env("NLP_S4_DIR"), GITHUB_DIR / "Hybride"),
}

# Identité des étudiants (noms tirés des dépôts GitHub de l'organisation Projet-NLP).
STUDENTS = {
    1: {
        "name": "Saidoun Ikram", "repo": "Saidoun-Ikram",
        "method": "Word Count", "key": "wordcount",
        "themes": ["detective_fiction", "novels"],
        "contribution": "Collecte du corpus (romans policiers / romans), prétraitement et représentation "
                        "par comptage de mots (Bag of Words) construite sans CountVectorizer.",
    },
    2: {
        "name": "Chibane Ramzi", "repo": "Chibane-ramzi",
        "method": "TF-IDF", "key": "tfidf",
        "themes": ["histoire", "philosophie"],
        "contribution": "Collecte du corpus (histoire / philosophie), TF-IDF implémenté à la main avec "
                        "normalisation L2, réglage des classifieurs par validation croisée sur le train.",
    },
    3: {
        "name": "Boussaidi Raouf", "repo": "Boussaidi-raouf",
        "method": "Word2Vec", "key": "word2vec",
        "themes": ["politique", "critique_litteraire"],
        "contribution": "Collecte du corpus (politique / critique littéraire), embeddings Word2Vec appris "
                        "sur le train et moyennés par livre.",
    },
    4: {
        "name": "Boumia Athmane", "repo": "Boumia_athmane",
        "method": "FastText / Hybride (TF-IDF + FastText)", "key": "hybrid",
        "themes": ["economie", "science_fiction"],
        "contribution": "Collecte du corpus (économie / science-fiction) et nouvelle représentation "
                        "visant le problème OOV : FastText (sous-mots) et version hybride TF-IDF + FastText.",
    },
}

THEME_LABELS = {
    "detective_fiction": "Romans policiers", "novels": "Romans",
    "histoire": "Histoire", "philosophie": "Philosophie",
    "politique": "Politique", "critique_litteraire": "Critique littéraire",
    "economie": "Économie", "science_fiction": "Science-fiction",
}

# Représentations affichées dans les comparaisons.
REPRESENTATIONS = {
    "wordcount": {"label": "Word Count", "student": 1},
    "tfidf": {"label": "TF-IDF", "student": 2},
    "word2vec": {"label": "Word2Vec Skip-gram", "student": 3},
    "word2vec_cbow": {"label": "Word2Vec CBOW", "student": 3},
    "fasttext": {"label": "FastText (variante S4)", "student": 4},
    "hybrid": {"label": "Hybride TF-IDF + FastText (S4)", "student": 4},
}

CLASSIFIERS = ["SVM", "Decision Tree", "Random Forest", "KNN", "Logistic Regression"]

PALETTE = {
    "wordcount": "#5FA8D3",
    "tfidf": "#E2B04A",
    "word2vec": "#43B9A4",
    "word2vec_cbow": "#8BD17C",
    "fasttext": "#B58CF0",
    "hybrid": "#E0708A",
}

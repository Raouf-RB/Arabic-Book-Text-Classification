"""Textes descriptifs des méthodes (issus des scripts des étudiants, non des résultats)."""

METHODS = {
    "wordcount": {
        "title": "Word Count (Bag of Words)",
        "student": 1,
        "summary": "Chaque livre devient un vecteur d'effectifs : la composante j contient le nombre d'occurrences "
                   "du mot j du vocabulaire dans le livre. Aucune pondération, aucun ordre des mots.",
        "formula": r"x_{d,j} = n(t_j, d)",
        "params": {
            "Implémentation": "Comptage manuel sur les tokens prétraités (sans CountVectorizer)",
            "Vocabulaire": "Tous les mots du train (le test ne sert jamais à construire le vocabulaire)",
            "Dimension": "= taille du vocabulaire du train",
            "Mots hors vocabulaire": "Ignorés au moment de la transformation du test",
        },
        "strengths": ["Très simple et facile à interpréter.", "Aucun apprentissage de représentation.",
                      "Conserve toute l'information lexicale du train."],
        "limits": ["Vecteurs creux de très grande dimension (≈ 10⁵) pour 34 documents d'entraînement.",
                   "Les mots très fréquents dominent (pas d'IDF).",
                   "Les mots absents du train sont perdus (OOV)."],
    },
    "tfidf": {
        "title": "TF-IDF",
        "student": 2,
        "summary": "Variante du comptage qui pondère chaque mot par sa fréquence dans le livre (TF) et sa rareté "
                   "dans le corpus d'entraînement (IDF) : un mot présent partout pèse moins.",
        "formula": r"\mathrm{TF}(t,d)=\frac{n(t,d)}{n(d)},\quad \mathrm{IDF}(t)=\log\frac{N}{n(t)+1},"
                   r"\quad x_{d,t}=\mathrm{TF}\cdot\mathrm{IDF}\ (\text{puis normalisation L2})",
        "params": {
            "Implémentation": "TF-IDF écrit à la main (sans TfidfVectorizer)",
            "Vocabulaire / IDF": "Calculés sur le train uniquement",
            "Normalisation": "Chaque vecteur divisé par sa norme L2 (option NORMALISER = True)",
            "Mots hors vocabulaire": "Ignorés (poids nul)",
        },
        "strengths": ["Réduit le poids des mots communs à tous les livres.",
                      "Reste interprétable (poids par mot).",
                      "Réglage des classifieurs par validation croisée sur le train seul."],
        "limits": ["Toujours creux et de grande dimension (≈ 1,5·10⁵ mots).",
                   "Aucune notion de sens : deux mots synonymes sont deux dimensions indépendantes.",
                   "Les mots absents du train sont perdus (OOV)."],
    },
    "word2vec": {
        "title": "Word2Vec",
        "student": 3,
        "summary": "Chaque mot est représenté par un vecteur dense appris sur les livres du train. S3 a entraîné deux "
                   "architectures : Skip-gram (prédit le contexte à partir du mot) et CBOW (prédit le mot à partir de son "
                   "contexte). Le vecteur d'un livre est la moyenne des vecteurs de ses mots connus.",
        "formula": r"x_d=\frac{1}{|d|}\sum_{t\in d,\ t\in V}\mathbf{w}_t",
        "params": {
            "Modèle": "gensim Word2Vec, Skip-gram (sg=1) et CBOW (sg=0)",
            "Dimension": "100",
            "Fenêtre / min_count / epochs": "5 / 1 / 30 (workers=1, seed=42)",
            "Entraînement": "Sur les livres du train uniquement",
            "Mots hors vocabulaire": "Ignorés dans la moyenne ; le taux OOV est mesuré",
        },
        "strengths": ["Représentation dense et compacte (100 dimensions).",
                      "Capture des similarités de contexte entre mots."],
        "limits": ["Appris sur seulement 34 livres : peu de données pour des embeddings.",
                   "Un mot jamais vu à l'entraînement n'a pas de vecteur (OOV).",
                   "La moyenne efface l'ordre et dilue les mots importants."],
    },
    "hybrid": {
        "title": "Nouvelle représentation : FastText et Hybride (TF-IDF + FastText)",
        "student": 4,
        "summary": "Réponse au problème OOV de l'arabe (langue très flexionnelle : préfixes, suffixes, clitiques). "
                   "FastText décompose chaque mot en n-grammes de caractères et peut donc fournir un vecteur à un mot "
                   "jamais vu. La version hybride concatène ces vecteurs de livre avec un TF-IDF de mots et bigrammes.",
        "formula": r"x_d=\big[\ \mathrm{TFIDF}_{1\text{-}2\text{ grammes}}(d)\ \ \Vert\ \ \overline{\mathrm{FastText}}(d)\ \big]",
        "params": {
            "FastText": "gensim FastText, 200 dimensions, fenêtre 5, min_count 1, 30 epochs, seed 42",
            "Vecteur de livre": "Moyenne des vecteurs des tokens (les mots inconnus reçoivent un vecteur via leurs n-grammes)",
            "Hybride": "TF-IDF (1-2 grammes, max_features = 5000, min_df = 2) + FastText 200 → 5200 dimensions",
            "Entraînement": "Sur le train uniquement",
        },
        "strengths": ["Un vecteur existe même pour un mot absent du train (via les n-grammes de caractères).",
                      "L'hybride garde l'information lexicale du TF-IDF en plus du sens porté par FastText."],
        "limits": ["Plus lourd à entraîner que le simple comptage.",
                   "Le dépôt ne contient ni vocabulaire ni taux OOV : le bénéfice « anti-OOV » n'est pas mesuré ici.",
                   "Aucune expérience sans sous-mots sur le même corpus : l'effet des n-grammes n'est pas isolé."],
    },
}

CLASSIFIER_INFO = {
    "SVM": "SVC(kernel='linear')",
    "Decision Tree": "DecisionTreeClassifier",
    "Random Forest": "RandomForestClassifier(n_estimators=100)",
    "KNN": "KNeighborsClassifier(n_neighbors=5)",
    "Logistic Regression": "LogisticRegression(max_iter=1000)",
}

PREPROCESSING_STEPS = [
    "Collecte des livres sur safahat.org (25 livres par thème, texte intégral).",
    "Nettoyage du texte arabe (normalisation des lettres, suppression des diacritiques et du tatwīl).",
    "Suppression des mots vides (stopwords arabes) et tokenisation.",
    "Séparation train / test par livre (34 / 16, 2/3 – 1/3, graine 42) avant toute vectorisation.",
    "Le prétraitement des livres peut différer d'une personne à l'autre selon son thème.",
]

CV_INTRO = (
    "La validation croisée à k plis découpe le jeu d'entraînement en k parties. À chaque tour, k − 1 parties servent à "
    "entraîner le modèle et la partie restante à le valider ; on répète k fois, puis on fait la moyenne des scores. "
    "Avec seulement 34 livres d'entraînement, cette moyenne est plus stable qu'un unique découpage. Elle ne touche jamais "
    "le jeu de test, qui reste réservé à l'évaluation finale."
)

CV_USAGE = [
    ("S1 · Word Count", "5 plis, accuracy",
     "evaluate_kfold.py évalue chaque classifieur par validation croisée à 5 plis sur le train (cross_val_score)."),
    ("S2 · TF-IDF", "5 plis stratifiés par thème",
     "Sert à choisir les hyperparamètres de chaque classifieur : le jeu de paramètres au meilleur score moyen est retenu, "
     "sur le train seul."),
    ("S3 · Word2Vec", "5 plis stratifiés",
     "Word2Vec est ré-entraîné à chaque pli pour éviter toute fuite d'information ; les scores sont dans cv_summary."),
    ("S4 · FastText / Hybride", "5 plis × 5 répétitions, F1 pondérée",
     "GridSearchCV avec RepeatedStratifiedKFold pour régler les modèles de la version hybride, puis test final."),
]


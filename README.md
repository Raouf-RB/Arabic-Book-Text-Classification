# Arabic Book Text Classification

Thematic classification of Arabic books collected from [safahat.org](https://www.safahat.org), comparing four text representations and five classifiers, with an interactive Streamlit dashboard.

NLP mini-project, Master 2 HPC (USTHB, 2026/2027). It reproduces and extends the study by Sabri, El Beggar and Kissi (2022), *Comparative study of Arabic text classification using feature vectorization methods* (Procedia Computer Science, vol. 198, pp. 269-275, [doi:10.1016/j.procs.2021.12.239](https://doi.org/10.1016/j.procs.2021.12.239)).

> **Live demo:** [Open the Streamlit application](https://arabic-book-text-classification.streamlit.app/)

## Screenshots

![Home](docs/dashboard_accueil.png)

![Results](docs/results.png)

![Comparison](docs/comparison.png)

## Overview

Each of the four parts is a self-contained pipeline (scraping → preprocessing → vectorization → evaluation) on its **own pair of themes**, with 50 books per part (25 per theme, 34 train / 16 test, seed 42). The five classifiers are SVM, Decision Tree, Random Forest, KNN and Logistic Regression.

| Part | Folder | Representation | Themes |
|---|---|---|---|
| 1 | `github/Word_Count` | Word Count (Bag of Words, built from scratch) | detective fiction / novels |
| 2 | `github/TF-IDF` | TF-IDF (hand-written, L2-normalised, hyper-parameters tuned by 5-fold CV on train) | history / philosophy |
| 3 | `github/Word2Vec` | Word2Vec Skip-gram **and** CBOW (mean pooling) | politics / literary criticism |
| 4 | `github/Hybride` | FastText (sub-words, targets the OOV problem) and hybrid TF-IDF + FastText | economics / science fiction |

Plus `interface/`, a Streamlit dashboard that reads the results of the four parts and compares them, and `Documentations/` (project report and assignment brief).

### Test accuracy (16 held-out books per part)

| Classifier | Word Count | TF-IDF | Word2Vec Skip-gram | Word2Vec CBOW | FastText | Hybrid |
|---|---:|---:|---:|---:|---:|---:|
| SVM | 0.750 | 1.000 | 0.813 | 0.813 | 1.000 | 1.000 |
| Decision Tree | 0.688 | 0.750 | 0.750 | 0.563 | 1.000 | 0.875 |
| Random Forest | 0.625 | 0.938 | 0.813 | 0.750 | 1.000 | 1.000 |
| KNN | 0.563 | 1.000 | 0.813 | 0.813 | 1.000 | 1.000 |
| Logistic Regression | 0.938 | 1.000 | 0.813 | 0.813 | 1.000 | 1.000 |

> **Read with care.** The four parts use *different themes*, so scores are not directly comparable. With 16 test books, one mistake is 6.25 points of accuracy, so confidence intervals are wide. The dashboard's *Comparaison* page discusses this in detail.

## Repository layout

```
.
├── README.md
├── requirements.txt            # one file for all parts and the dashboard
├── Documentations/             # report, assignment brief
├── github/
│   ├── Word_Count/             # Part 1
│   ├── TF-IDF/                 # Part 2
│   ├── Word2Vec/               # Part 3
│   └── Hybride/                # Part 4
│       └── src/ , data/ , results/   (same idea in every part)
└── interface/                  # Streamlit dashboard
    ├── app.py, pages/, components/, utils/, tools/
    └── oov_snapshots/          # small OOV statistics read by the dashboard
```

## Installation (full project: pipelines + dashboard)

Python 3 (tested with 3.12).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The NLTK Arabic stop-words list is downloaded automatically on the first preprocessing run, so an internet connection is needed once.

## Running the dashboard

The repository already contains the saved results, so no pipeline has to be run first:

```bash
pip install -r interface/requirements.txt      # dashboard only (light)
streamlit run interface/app.py
```

The dashboard only **reads** the parts' files (it never modifies them). Metrics come from each part's saved `results/` CSV files. If a part has none, the dashboard recomputes them with the same classifiers and seed, and marks them as *recalculé*. A missing file is shown as *indisponible*; nothing is invented.

Folder locations can be overridden with the environment variables `NLP_S1_DIR`, `NLP_S2_DIR`, `NLP_S3_DIR`, `NLP_S4_DIR`.

## Running the pipelines

**Every command must be run from inside the part's own folder** (all paths are relative), e.g. `cd github/TF-IDF`.

### Part 1: Word Count (`github/Word_Count`)

```bash
python src/collection/scraper.py --per-theme 25
python src/preprocessing/cleaner.py
python src/evaluations/evaluate.py            # train/test + confusion matrices
python src/evaluations/evaluate_kfold.py      # k-fold cross-validation
python src/evaluations/save_results.py        # -> results/student_1_results.csv
```

### Part 2: TF-IDF (`github/TF-IDF`)

```bash
python -m src.scraping.scraper_safahat --limit 25
python -m src.preprocessing.preprocess_arabic
python -m src.vectorization.vectorize_tfidf
python -m src.evaluation.evaluate_tfidf       # -> results/tables, results/figures
```

### Part 3: Word2Vec (`github/Word2Vec`)

```bash
python -m src.scraping.scraper_safahat --limit 25
python -m src.preprocessing.preprocess_arabic
python -m src.vectorization.vectorize_word2vec            # both architectures (add --arch skipgram|cbow)
python -m src.evaluation.evaluate_word2vec                # test + 5-fold CV, Word2Vec retrained per fold
python -m src.evaluation.compare_arch_results             # Skip-gram vs CBOW, reads CSVs only
```

Word2Vec is retrained in each CV fold, so the evaluation step takes several minutes.

### Part 4: FastText / Hybrid (`github/Hybride`)

```bash
python src/scrapping/collect_books.py --per-theme 25 --output data/raw/student_4_books.jsonl
python src/processing/preprocessing.py
python src/vectorization/vectorize.py                     # -> data/vectorized/
python src/evaluation/model.py                            # test-set results
python src/evaluation/cross_validation_model.py           # grid search + repeated CV
python src/evaluation/save_results.py                     # -> results/student_4_results.csv
```

Keep `--output data/raw/student_4_books.jsonl` for the scraper: the later steps expect the `student_4_*` file names (the scraper's default output name is `books.jsonl`).

## Data and copyright

The books come from safahat.org (Hindawi Foundation), whose terms allow free personal use but **forbid redistributing the texts**. For that reason the raw and tokenised corpora (`data/raw/`, `data/processed/*.jsonl`) and the large regenerable model files are **not versioned** (see `.gitignore`). Regenerate them with the scrapers above. All scrapers pause between requests (Parts 2 and 3 also check `robots.txt`). If the site changes, the selected books may differ slightly from the ones used for the reported results.

What *is* versioned: source code, result tables, the small vectorized matrices of Part 4, the dashboard, and `interface/oov_snapshots/*.json`.

> Without the corpora, the dashboard's *Corpus* page cannot show book texts; the *Résultats*, *Méthodes* and *Comparaison* pages work normally.

## Reproducibility notes

- Seed 42 everywhere; stratified split of about 2/3 train and 1/3 test.
- Classifier hyper-parameters differ between parts (e.g. Part 2 tunes them by cross-validation, Part 3 fixes them). They are documented in each script.
- Parts 1 and 2 report binary metrics, Part 4 weighted metrics (identical to accuracy on a balanced test set).
- scikit-learn version differences can shift a few scores slightly (mostly Random Forest).

## Authors

| Part | Author |
|---|---|
| Word Count | Saidoun Ikram |
| TF-IDF | Chibane Ramzi |
| Word2Vec | Boussaidi Raouf |
| FastText / Hybrid | Boumia Athmane |
| Dashboard | see `interface/` |

## References

- T. Sabri, O. El Beggar, M. Kissi, *Comparative study of Arabic text classification using feature vectorization methods*, Procedia Computer Science 198 (2022) 269-275.
- Arabic stop-words list: [mohataher/arabic-stop-words](https://github.com/mohataher/arabic-stop-words), completed with NLTK's list.
"""Chargement et harmonisation des résultats des 4 étudiants (lecture seule).

Schéma unifié (une ligne par représentation × classifieur) :
student, representation, model, accuracy, precision, recall, f1, protocol, source, average,
positive_class, labels, confusion, n_train, n_test, n_features, extra...

source = "sauvegardé"  : lu tel quel dans un fichier produit par l'étudiant.
source = "recalculé"   : recalculé par l'interface avec les mêmes classifieurs/paramètres (S1, S4), uniquement si l'étudiant n'a pas de results/student_N_results.csv.
Rien n'est inventé : une valeur absente reste NaN / None et l'interface affiche « indisponible ».
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import CACHE_DIR, CLASSIFIERS, REPOS, REPRESENTATIONS
from utils import oov as oov_mod
from utils import recompute

SAVED, RECOMPUTED = "sauvegardé", "recalculé"

BASE_COLS = ["student", "representation", "model", "accuracy", "precision", "recall", "f1",
             "protocol", "source", "average", "positive_class", "labels", "confusion",
             "n_train", "n_test", "n_features", "cv_score", "train_time_s", "best_params"]


def _confusion_from_predictions(y_true, y_pred, labels):
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(y_true, y_pred, labels=labels).tolist()


def _row(**kw):
    r = {c: None for c in BASE_COLS}
    r.update(kw)
    return r


# ------------------------------------------------------------------ S2 -----------------------
def load_student2() -> tuple[list[dict], dict]:
    repo = REPOS[2]
    t = repo / "results" / "tables"
    rows, extra, notes = [], {}, []
    res_f, val_f, pred_f = (t / "student_2_tfidf_results.csv", t / "student_2_tfidf_results_val.csv",
                            t / "student_2_tfidf_predictions.csv")
    if not res_f.exists():
        return [], {"missing": [str(res_f)]}
    preds = pd.read_csv(pred_f, dtype={"id": str}) if pred_f.exists() else None
    labels = sorted(preds["y_true"].unique()) if preds is not None else ["histoire", "philosophie"]
    for protocol, f in (("Test", res_f), ("Validation", val_f)):
        if not f.exists():
            continue
        df = pd.read_csv(f)
        for _, r in df.iterrows():
            conf = None
            if protocol == "Test" and preds is not None and r["model"] in preds:
                conf = _confusion_from_predictions(preds["y_true"], preds[r["model"]], labels)
            rows.append(_row(student=2, representation="tfidf", model=r["model"], accuracy=r["accuracy"],
                             precision=r["precision"], recall=r["recall"], f1=r["f1"], protocol=protocol,
                             source=SAVED, average="binaire", positive_class=labels[1], labels=labels,
                             confusion=conf, n_train=r.get("n_train"), n_test=r.get("n_test"),
                             n_features=r.get("n_features"), cv_score=r.get("cv_score"),
                             train_time_s=r.get("train_time_s"),
                             best_params=r.get("best_params") if isinstance(r.get("best_params"), str) else None))
    return rows, extra


# ------------------------------------------------------------------ S3 -----------------------
def load_student3() -> tuple[list[dict], dict]:
    """S3 a entraîné Word2Vec en Skip-gram (fichiers student_3_word2vec_*) et en CBOW (student_3_word2vec_cbow_*)."""
    t = REPOS[3] / "results" / "tables"
    archs = (("word2vec", "student_3_word2vec"), ("word2vec_cbow", "student_3_word2vec_cbow"))
    rows, extra = [], {"cv_by_rep": {}}
    missing = []
    for rep, stem in archs:
        res_f, pred_f, cv_f = t / f"{stem}_test_results.csv", t / f"{stem}_test_predictions.csv", t / f"{stem}_cv_summary.csv"
        if not res_f.exists():
            missing.append(str(res_f))
            continue
        df = pd.read_csv(res_f)
        preds = pd.read_csv(pred_f, dtype={"id": str}) if pred_f.exists() else None
        labels = sorted(preds["y_true"].unique()) if preds is not None else ["critique_litteraire", "politique"]
        pos = df["positive_class"].iloc[0] if "positive_class" in df else labels[1]
        cv = pd.read_csv(cv_f) if cv_f.exists() else None
        for _, r in df.iterrows():
            conf = (_confusion_from_predictions(preds["y_true"], preds[r["model"]], labels)
                    if preds is not None and r["model"] in preds else None)
            cv_score = None
            if cv is not None:
                m = cv[cv["model"] == r["model"]]
                if not m.empty:
                    cv_score = float(m["accuracy_mean"].iloc[0])
            rows.append(_row(student=3, representation=rep, model=r["model"], accuracy=r["accuracy"],
                             precision=r["precision"], recall=r["recall"], f1=r["f1"], protocol="Test", source=SAVED,
                             average="binaire", positive_class=pos, labels=labels, confusion=conf,
                             n_train=r.get("n_train"), n_test=r.get("n_test"), n_features=r.get("n_features"),
                             train_time_s=r.get("train_time_s"), cv_score=cv_score))
        if cv is not None:
            extra["cv_by_rep"][rep] = cv
        if "oov" not in extra and "test_oov_rate_mean" in df:   # le vocabulaire et le test sont les mêmes pour les 2 architectures
            extra["oov"] = {"vocabulary_size": int(df["vocabulary_size"].iloc[0]), "oov_token_rate": None,
                            "oov_doc_mean": float(df["test_oov_rate_mean"].iloc[0]),
                            "source": "fichier de l'étudiant (taux OOV moyen par livre)"}
        cfg = REPOS[3] / "data" / "processed" / ("word2vec" if rep == "word2vec" else "word2vec_cbow") / "config_and_oov.json"
        if cfg.exists() and extra.get("oov_cfg") is None:
            try:
                c = json.load(open(cfg, encoding="utf-8"))
                extra["oov_cfg"] = {"vocabulary_size": int(c["vocabulary_size"]),
                                    "oov_token_rate": c["test_oov_tokens"] / c["test_total_tokens"],
                                    "oov_doc_mean": float(c["test_oov_rate_mean"]), "oov_tokens": int(c["test_oov_tokens"]),
                                    "test_tokens": int(c["test_total_tokens"]),
                                    "source": "fichier de l'étudiant (config_and_oov.json)"}
            except Exception:
                pass
    if extra.get("oov_cfg"):
        extra["oov"] = extra.pop("oov_cfg")
    if not rows:
        return [], {"missing": missing}
    cmp_f = t / "student_3_word2vec_skipgram_vs_cbow.csv"
    if cmp_f.exists():
        try:
            c = pd.read_csv(cmp_f, index_col=0)
            c = c[~c.index.astype(str).str.startswith("Moyenne")]
            tab = pd.DataFrame({
                "Classifieur": c.index,
                "Test acc. Skip-gram": c["test_acc_Skip-gram"].values, "Test acc. CBOW": c["test_acc_CBOW"].values,
                "CV acc. Skip-gram": c["cv_acc_Skip-gram"].values, "CV acc. CBOW": c["cv_acc_CBOW"].values})
            extra["arch_compare"] = tab
        except Exception:
            pass
    return rows, extra


# ------------------------------------------------------------------ S1 / S4 (recalcul) -------
def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.json"


def _cached(name: str, fn, repo: Path, force: bool = False):
    """Cache JSON dans interface/cache/. Invalidé si le dépôt change de chemin."""
    p = _cache_path(name)
    if p.exists() and not force:
        try:
            d = json.load(open(p, encoding="utf-8"))
            if d.get("_repo") == str(repo):
                return d
        except Exception:
            pass
    d = fn(repo)
    d["_repo"] = str(repo)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return d


def _load_saved_csv(student: int, repo: Path):
    """Lit results/student_N_results.csv (produit par le script save_results.py de l'étudiant).

    Retourne la liste de lignes, ou None si le fichier est absent ou illisible (on recalcule alors)."""
    f = repo / "results" / f"student_{student}_results.csv"
    if not f.exists():
        return None
    try:
        df = pd.read_csv(f)
        rows = []
        for _, r in df.iterrows():
            labels = str(r["labels"]).split("|")
            pos = r.get("positive_class")
            pos = pos if isinstance(pos, str) and pos else None
            cv = r.get("cv_accuracy_mean")
            rows.append(_row(student=student, representation=r["representation"], model=r["classifier"],
                             accuracy=r["accuracy"], precision=r["precision"], recall=r["recall"], f1=r["f1"],
                             protocol="Test", source=SAVED,
                             average="binaire" if r["average"] == "binary" else "pondérée",
                             positive_class=pos, labels=labels, confusion=json.loads(r["confusion"]),
                             n_train=r["n_train"], n_test=r["n_test"], n_features=r["n_features"],
                             cv_score=None if pd.isna(cv) else float(cv)))
        return rows or None
    except Exception:
        return None


def load_student1(force: bool = False) -> tuple[list[dict], dict]:
    repo = REPOS[1]
    saved = _load_saved_csv(1, repo)
    if saved:
        return saved, {}
    if not (repo / "data" / "processed" / "books_preprocessed.jsonl").exists():
        return [], {"missing": [str(repo / "data/processed/books_preprocessed.jsonl")]}
    d = _cached("recalc_student1_wordcount", recompute.recompute_student1, repo, force)
    rows = []
    for name, m in d["models"].items():
        rows.append(_row(student=1, representation="wordcount", model=name, accuracy=m["accuracy"],
                         precision=m["precision"], recall=m["recall"], f1=m["f1"], protocol="Test",
                         source=RECOMPUTED, average="binaire", positive_class=d["positive"], labels=d["labels"],
                         confusion=m["confusion"], n_train=d["n_train"], n_test=d["n_test"],
                         n_features=d["n_features"]))
    extra = {"oov": {"vocabulary_size": d["vocabulary_size"], "oov_token_rate": d["oov_token_rate"],
                     "oov_doc_mean": d["oov_doc_mean"], "oov_tokens": d["oov_tokens"],
                     "test_tokens": d["test_tokens"],
                     "source": "calculé par l'interface (vocabulaire du train vs tokens du test)"}}
    return rows, extra


def load_student4(force: bool = False) -> tuple[list[dict], dict]:
    repo = REPOS[4]
    saved = _load_saved_csv(4, repo)
    if saved:
        return saved, {"oov": None}
    if not (repo / "data" / "vectorized" / "y_train.npy").exists():
        return [], {"missing": [str(repo / "data/vectorized/y_train.npy")]}
    d = _cached("recalc_student4_fasttext_hybrid", recompute.recompute_student4, repo, force)
    rows = []
    for key, rep in d["representations"].items():
        for name, m in rep["models"].items():
            rows.append(_row(student=4, representation=key, model=name, accuracy=m["accuracy"],
                             precision=m["precision"], recall=m["recall"], f1=m["f1"], protocol="Test",
                             source=RECOMPUTED, average="pondérée", positive_class=None, labels=d["labels"],
                             confusion=m["confusion"], n_train=d["n_train"], n_test=d["n_test"],
                             n_features=rep["n_features"]))
    return rows, {"oov": None}


# ------------------------------------------------------------------ Agrégat -------------------
def load_all(force: bool = False) -> tuple[pd.DataFrame, dict, list[str]]:
    """Retourne (résultats, extras par étudiant, avertissements)."""
    rows, extras, warnings = [], {}, []
    for s, fn in ((1, load_student1), (2, load_student2), (3, load_student3), (4, load_student4)):
        try:
            r, e = fn(force) if s in (1, 4) else fn()
        except Exception as exc:  # pas de plantage de l'interface : on signale
            r, e = [], {}
            warnings.append(f"Étudiant {s} : erreur de chargement ({type(exc).__name__}: {exc})")
        if not r:
            warnings.append(f"Étudiant {s} : aucun résultat trouvé"
                            + (f" (fichier attendu : {e['missing'][0]})" if e.get("missing") else ""))
        if True:  # OOV unifié : fichier prétraité local, sinon instantané, sinon valeur sauvegardée (S3)
            try:
                o = oov_mod.load_oov(s)
            except Exception as exc:
                o = None
                warnings.append(f"Étudiant {s} : calcul OOV impossible ({type(exc).__name__}: {exc})")
            if o and not e.get("oov"):
                e["oov"] = o
        rows += r
        extras[s] = e
    df = pd.DataFrame(rows, columns=BASE_COLS)
    if not df.empty:
        for c in ("accuracy", "precision", "recall", "f1", "n_train", "n_test", "n_features", "cv_score", "train_time_s"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["rep_label"] = df["representation"].map(lambda k: REPRESENTATIONS[k]["label"])
        df["model"] = pd.Categorical(df["model"], CLASSIFIERS, ordered=True)
    return df, extras, warnings

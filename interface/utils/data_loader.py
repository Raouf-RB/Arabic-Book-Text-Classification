"""Chargement (lecture seule) des corpus des 4 étudiants."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config import REPOS, STUDENTS, THEME_LABELS

# Fichiers candidats pour chaque étudiant (texte brut, texte prétraité, métadonnées).
CANDIDATES = {
    1: {"raw": ["data/raw/books.jsonl"], "processed": ["data/processed/books_preprocessed.jsonl"], "meta": []},
    2: {"raw": ["data/raw/student_2_books.jsonl"], "processed": ["data/processed/student_2_preprocessed.jsonl"],
        "meta": ["data/metadata/student_2_books.csv"]},
    3: {"raw": ["data/raw/student_3_books.jsonl"], "processed": ["data/processed/student_3_preprocessed.jsonl"],
        "meta": ["data/metadata/student_3_books.csv"]},
    4: {"raw": ["data/raw/student_4_books.jsonl"], "processed": ["data/processed/student_4_preprocessed.jsonl"],
        "meta": ["data/metadata/student_4_books.csv"]},
}


def _first(repo: Path, rels: list[str]) -> Path | None:
    for r in rels:
        p = repo / r
        if p.exists():
            return p
    return None


def corpus_files(student: int) -> dict:
    repo = REPOS[student]
    c = CANDIDATES[student]
    return {k: _first(repo, v) for k, v in c.items()}


def _iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


@st.cache_data(show_spinner=False)
def load_corpus_index() -> pd.DataFrame:
    """Une ligne par livre (sans le texte). Colonnes : student, theme, id, title, author, ... source."""
    frames = []
    for s in STUDENTS:
        files = corpus_files(s)
        df = None
        if files["processed"]:
            recs = []
            for r in _iter_jsonl(files["processed"]):
                recs.append({
                    "id": str(r.get("id")), "title": r.get("title"), "author": r.get("author"),
                    "theme": r.get("theme"), "url": r.get("url"), "n_chapters": r.get("n_chapters"),
                    "split": r.get("split"), "n_tokens": r.get("n_tokens", len(r.get("tokens", []))),
                    "n_chars_clean": len(r.get("text_clean", "")), "status": r.get("status"),
                    "description": r.get("description"),
                })
            df = pd.DataFrame(recs)
            if files["raw"]:
                raw = pd.DataFrame([{"id": str(r.get("id")), "n_chars_raw": len(r.get("text", ""))}
                                    for r in _iter_jsonl(files["raw"])])
                df = df.merge(raw, on="id", how="left")
            df["source"] = "corpus complet (texte + prétraitement)"
        elif files["raw"]:
            df = pd.DataFrame([{"id": str(r.get("id")), "title": r.get("title"), "author": r.get("author"),
                                "theme": r.get("theme"), "url": r.get("url"), "n_chapters": r.get("n_chapters"),
                                "n_chars_raw": len(r.get("text", ""))} for r in _iter_jsonl(files["raw"])])
            df["source"] = "texte brut seulement"
        elif files["meta"]:
            df = pd.read_csv(files["meta"], encoding="utf-8-sig")
            df["id"] = df["id"].astype(str)
            df = df.rename(columns={"n_words": "n_tokens"}) if "n_tokens" not in df else df
            df["source"] = "métadonnées seulement (texte absent du dépôt)"
        if df is None or df.empty:
            continue
        df["student"] = s
        df["theme_label"] = df["theme"].map(THEME_LABELS).fillna(df["theme"])
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["student", "theme", "id", "title"])
    return pd.concat(frames, ignore_index=True)


def corpus_availability() -> pd.DataFrame:
    """Résumé des fichiers trouvés par étudiant (pour signaler ce qui manque)."""
    rows = []
    for s, info in STUDENTS.items():
        f = corpus_files(s)
        rows.append({"Étudiant": f"S{s} — {info['name']}", "Dépôt": str(REPOS[s]),
                     "Dépôt trouvé": "oui" if REPOS[s].exists() else "non",
                     "Texte brut": "oui" if f["raw"] else "non",
                     "Texte prétraité": "oui" if f["processed"] else "non",
                     "Métadonnées": "oui" if f["meta"] else "non"})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def get_book_text(student: int, book_id: str) -> dict:
    """Texte brut et texte prétraité d'un livre (relu depuis le fichier, jamais modifié)."""
    f = corpus_files(student)
    out = {"raw": None, "clean": None, "tokens": None}
    if f["raw"]:
        for r in _iter_jsonl(f["raw"]):
            if str(r.get("id")) == str(book_id):
                out["raw"] = r.get("text")
                break
    if f["processed"]:
        for r in _iter_jsonl(f["processed"]):
            if str(r.get("id")) == str(book_id):
                out["clean"] = r.get("text_clean")
                out["tokens"] = r.get("tokens")
                if out["raw"] is None:
                    out["raw"] = r.get("text")
                break
    return out

"""Taux OOV (mots hors vocabulaire), calculé de la même façon pour les 4 étudiants, en lecture seule.

Définition commune : vocabulaire = ensemble des tokens du train ; OOV = tokens du test absents de ce vocabulaire.
  - oov_token_rate : part globale des tokens du test hors vocabulaire ;
  - oov_doc_mean   : moyenne, sur les livres du test, de la part de tokens hors vocabulaire (définition de S3).

Sources, dans l'ordre : (1) le fichier prétraité de l'étudiant s'il est présent en local, (2) un instantané
interface/oov_snapshots/student_N.json produit par tools/compute_oov.py, (3) sinon indisponible.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import INTERFACE_DIR, REPOS

PROCESSED = {
    1: "data/processed/books_preprocessed.jsonl",
    2: "data/processed/student_2_preprocessed.jsonl",
    3: "data/processed/student_3_preprocessed.jsonl",
    4: "data/processed/student_4_preprocessed.jsonl",
}
SNAPSHOT_DIR = INTERFACE_DIR / "oov_snapshots"


def compute_from_file(path: Path) -> dict | None:
    train_vocab: set[str] = set()
    test_docs: list[list[str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("status", "ok") != "ok":
                continue
            toks = d.get("tokens") or []
            if d.get("split") == "train":
                train_vocab.update(toks)
            elif d.get("split") == "test":
                test_docs.append(toks)
    if not train_vocab or not test_docs:
        return None
    n_tok = sum(len(t) for t in test_docs)
    n_oov = sum(1 for t in test_docs for w in t if w not in train_vocab)
    per_doc = [sum(1 for w in t if w not in train_vocab) / max(1, len(t)) for t in test_docs]
    return {"vocabulary_size": len(train_vocab), "oov_token_rate": n_oov / max(1, n_tok),
            "oov_doc_mean": float(np.mean(per_doc)), "oov_tokens": int(n_oov), "test_tokens": int(n_tok),
            "n_test_docs": len(test_docs)}


def load_oov(student: int) -> dict | None:
    f = REPOS[student] / PROCESSED[student]
    if f.exists():
        res = compute_from_file(f)
        if res:
            res["source"] = "calculé par l'interface à partir du fichier prétraité de l'étudiant"
            return res
    snap = SNAPSHOT_DIR / f"student_{student}.json"
    if snap.exists():
        try:
            res = json.load(open(snap, encoding="utf-8"))
            res["source"] = "instantané calculé avec tools/compute_oov.py sur le fichier prétraité de l'étudiant"
            return res
        except Exception:
            return None
    return None

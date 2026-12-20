"""Façade unique utilisée par les pages : met en cache et expose des helpers simples."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config import REPRESENTATIONS, STUDENTS
from utils import results_loader


@st.cache_data(show_spinner="Chargement des résultats (la première fois, S1 et S4 sont recalculés puis mis en cache)…")
def get_results(force: bool = False):
    return results_loader.load_all(force)


def test_results() -> pd.DataFrame:
    df, _, _ = get_results()
    return df[df["protocol"] == "Test"].copy() if not df.empty else df


def best_per_representation(df: pd.DataFrame, metric: str = "f1") -> pd.DataFrame:
    """Meilleur classifieur par représentation (égalités conservées)."""
    if df.empty:
        return df
    best = df.groupby("representation", observed=True)[metric].transform("max")
    return df[df[metric] == best]


def fmt(v, pct: bool = True) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "indisponible"
    return f"{v * 100:.1f} %" if pct else f"{v:.4f}"


def student_label(s: int) -> str:
    return f"S{s} · {STUDENTS[s]['name']}"

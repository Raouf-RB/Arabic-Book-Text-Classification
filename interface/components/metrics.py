import pandas as pd
import streamlit as st

from components.ui import stat_card
from utils.integration import fmt


def kpi_row(items: list[tuple[str, object, str]]):
    cols = st.columns(len(items))
    for c, (label, value, sub) in zip(cols, items):
        with c:
            stat_card(label, value, sub)


def metric_row(row: pd.Series):
    cols = st.columns(4)
    for c, (lab, key) in zip(cols, (("Accuracy", "accuracy"), ("Precision", "precision"),
                                    ("Recall", "recall"), ("F1", "f1"))):
        with c:
            stat_card(lab, fmt(row[key]))

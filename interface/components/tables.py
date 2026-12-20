"""Tableaux HTML thématiques (maîtrise totale du style, RTL automatique via dir="auto")."""
from __future__ import annotations

import html

import pandas as pd

from components.ui import md
from config import REPRESENTATIONS, STUDENTS


def results_table(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "Représentation": df["representation"].map(lambda k: REPRESENTATIONS[k]["label"]),
        "Étudiant": df["student"].map(lambda s: f"S{s} · {STUDENTS[s]['name']}"),
        "Classifieur": df["model"].astype(str),
        "Accuracy": df["accuracy"], "Precision": df["precision"], "Recall": df["recall"], "F1": df["f1"],
        "Moyenne P/R/F1": df["average"], "Origine": df["source"],
    })
    return out.reset_index(drop=True)


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = correct / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _cell(v, fmt):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return '<span style="color:#6F7894">indisponible</span>'
    if fmt:
        return html.escape(fmt(v) if callable(fmt) else format(v, fmt))
    return html.escape(str(v))


def html_table(df: pd.DataFrame, *, num: dict | None = None, bars: dict | None = None, links: tuple = (),
               dot_col: str | None = None, dot_colors: dict | None = None, muted: tuple = (),
               max_height: int | None = None, raw: tuple = ()):
    """num   : {colonne: format}      colonnes numériques alignées à droite
       bars  : {colonne: (min, max)}  barre discrète proportionnelle dans la cellule
       links : colonnes contenant une URL
       raw   : colonnes dont la valeur est déjà du HTML sûr (pastilles)
       dot_col / dot_colors : pastille de couleur devant la valeur (identité d'une méthode)"""
    num, bars = num or {}, bars or {}
    head = "".join(f'<th class="{"num" if c in num else ""}">{html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            if c in num:
                inner = _cell(v, num[c])
                bar = ""
                if c in bars and v is not None and not pd.isna(v):
                    lo, hi = bars[c]
                    w = max(0.0, min(1.0, (float(v) - lo) / (hi - lo))) * 100
                    bar = f'<span class="bar" style="width:{w:.0f}%"></span>'
                tds.append(f'<td class="num">{bar}<span class="v">{inner}</span></td>')
            elif c in raw:
                tds.append(f"<td>{v}</td>")
            elif c in links:
                tds.append(f'<td><a href="{html.escape(str(v))}" target="_blank" rel="noopener">ouvrir</a></td>'
                           if isinstance(v, str) and v else "<td></td>")
            else:
                dot = ""
                if c == dot_col and dot_colors and v in dot_colors:
                    dot = f'<span class="dot" style="background:{dot_colors[v]}"></span>'
                cls = ' class="muted"' if c in muted else ""
                tds.append(f'<td dir="auto"{cls}>{dot}{_cell(v, None)}</td>')
        rows.append("<tr>" + "".join(tds) + "</tr>")
    style = f' style="max-height:{max_height}px"' if max_height else ""
    md(f'<div class="tbl-wrap"{style}><table class="tbl"><thead><tr>{head}</tr></thead>'
       f'<tbody>{"".join(rows)}</tbody></table></div>')

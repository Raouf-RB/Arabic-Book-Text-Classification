"""Graphiques Plotly (thème sombre cohérent)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import CLASSIFIERS, PALETTE, REPRESENTATIONS

BG = "rgba(0,0,0,0)"
TEXT = "#ECE8DD"
GRID = "#222B47"
MUTED = "#9CA5BD"
# Les classifieurs et les métriques ne sont PAS des méthodes : rampe neutre bleu-gris pour ne pas réutiliser les teintes des méthodes.
CLF_COLORS = ["#34457A", "#4A5E9C", "#6A7FC0", "#93A5DE", "#C2CDF3"]
METRIC_COLORS = ["#34457A", "#5870B5", "#8FA6E8", "#ECE8DD"]
METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1"}


def _layout(fig, title: str | None = None, height: int = 420):
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16, family="Newsreader, Georgia, serif", color=TEXT)) if title else None,
        paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TEXT, family="IBM Plex Sans, Segoe UI, sans-serif", size=12),
        height=height, margin=dict(l=44, r=16, t=56 if title else 16, b=44),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.18, x=0, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#1D2743", bordercolor="#2A3452", font=dict(color=TEXT, family="IBM Plex Sans, Segoe UI, sans-serif")))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


def grouped_bars(df: pd.DataFrame, metric: str, by: str = "representation", title: str | None = None):
    """by='representation' : x = classifieur, une couleur par représentation.
       by='model'          : x = représentation, une couleur par classifieur."""
    fig = go.Figure()
    if by == "representation":
        for rep in df["representation"].unique():
            d = df[df["representation"] == rep].sort_values("model")
            fig.add_bar(x=d["model"].astype(str), y=d[metric], name=REPRESENTATIONS[rep]["label"],
                        marker_color=PALETTE[rep], text=d[metric].map(lambda v: f"{v:.2f}"),
                        hovertemplate="%{x}<br>" + METRICS[metric] + " = %{y:.4f}<extra>%{fullData.name}</extra>")
    else:
        for clf, col in zip(CLASSIFIERS, CLF_COLORS):
            d = df[df["model"] == clf]
            if d.empty:
                continue
            fig.add_bar(x=[REPRESENTATIONS[r]["label"] for r in d["representation"]], y=d[metric], name=clf,
                        marker_color=col, text=d[metric].map(lambda v: f"{v:.2f}"),
                        hovertemplate="%{x}<br>" + METRICS[metric] + " = %{y:.4f}<extra>%{fullData.name}</extra>")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06)
    fig.update_yaxes(range=[0, 1.12], title=METRICS[metric])
    return _layout(fig, title)


def heatmap(df: pd.DataFrame, metric: str, title: str | None = None):
    piv = df.pivot_table(index="model", columns="rep_label", values=metric, observed=True)
    piv = piv.reindex([c for c in CLASSIFIERS if c in piv.index])
    fig = go.Figure(go.Heatmap(z=piv.values, x=list(piv.columns), y=list(piv.index), zmin=0.5, zmax=1,
                               colorscale=[[0, "#18213D"], [0.5, "#34509A"], [1, "#9DB9FF"]],
                               text=np.vectorize(lambda v: f"{v:.2f}")(piv.values), texttemplate="%{text}",
                               hovertemplate="%{y} · %{x}<br>%{z:.4f}<extra></extra>",
                               colorbar=dict(title=METRICS[metric])))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, 380)


def confusion_figure(conf, labels, title: str | None = None, height: int = 300):
    z = np.array(conf)
    fig = go.Figure(go.Heatmap(z=z, x=[f"prédit : {l}" for l in labels], y=[f"réel : {l}" for l in labels],
                               colorscale=[[0, "#18213D"], [1, "#4C6FD6"]], showscale=False,
                               text=z, texttemplate="%{text}", textfont=dict(size=22),
                               hovertemplate="%{y}<br>%{x}<br>n = %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, height)


def metrics_by_classifier(df: pd.DataFrame, title: str | None = None):
    """Un représentation : 4 métriques par classifieur."""
    fig = go.Figure()
    d = df.sort_values("model")
    for (m, lab), col in zip(METRICS.items(), METRIC_COLORS):
        fig.add_bar(x=d["model"].astype(str), y=d[m], name=lab, marker_color=col)
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06)
    fig.update_yaxes(range=[0, 1.05])
    return _layout(fig, title, 360)


def mean_with_spread(df: pd.DataFrame, metric: str, title: str | None = None):
    """Moyenne (± écart-type) sur les 5 classifieurs, par représentation."""
    g = df.groupby("representation", observed=True)[metric].agg(["mean", "std", "min", "max"]).reset_index()
    fig = go.Figure(go.Bar(x=[REPRESENTATIONS[r]["label"] for r in g["representation"]], y=g["mean"],
                           error_y=dict(type="data", array=g["std"].fillna(0), color="#9CA5BD", thickness=1.2, width=5),
                           marker_color=[PALETTE[r] for r in g["representation"]],
                           text=g["mean"].map(lambda v: f"{v:.3f}"), textposition="outside", cliponaxis=False,
                           hovertemplate="%{x}<br>moyenne = %{y:.4f}<extra></extra>"))
    fig.update_yaxes(range=[0, 1.15], title=f"{METRICS[metric]} moyenne (5 classifieurs)")
    return _layout(fig, title, 380)


def oov_bars(rows: list[dict], title: str | None = None):
    fig = go.Figure(go.Bar(x=[r["label"] for r in rows], y=[r["value"] * 100 for r in rows],
                           marker_color=[r["color"] for r in rows],
                           text=[f"{r['value'] * 100:.2f} %" for r in rows], textposition="outside", cliponaxis=False))
    fig.update_yaxes(title="Taux OOV (%)", rangemode="tozero")
    return _layout(fig, title, 360)


def histogram(df: pd.DataFrame, col: str, color: str, title: str | None = None, labels: dict | None = None):
    fig = go.Figure()
    for theme, d in df.groupby("theme_label"):
        fig.add_histogram(x=d[col], name=theme, opacity=0.75, nbinsx=15)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=(labels or {}).get(col, col))
    return _layout(fig, title, 340)

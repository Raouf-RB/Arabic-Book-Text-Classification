"""Accueil. Lancer avec : streamlit run interface/app.py"""
import plotly.graph_objects as go
import streamlit as st

from components import charts, mosaic
from components.sidebar import render_sidebar
from components.ui import ledger, md, section, setup_page, show_chart
from config import CLASSIFIERS, PALETTE, REPOS, STUDENTS
from utils import data_loader, integration

setup_page("Accueil")
render_sidebar()

df, extras, warns = integration.get_results()
corpus = data_loader.load_corpus_index()
test = df[df["protocol"] == "Test"] if not df.empty else df
KEY = {1: "wordcount", 2: "tfidf", 3: "word2vec", 4: "hybrid"}


def books_count(s: int):
    n = int((corpus["student"] == s).sum()) if not corpus.empty else 0
    if n:
        return n
    t = test[test["student"] == s] if not test.empty else test
    return int(t["n_train"].iloc[0] + t["n_test"].iloc[0]) if len(t) else None


counts = {s: books_count(s) for s in STUDENTS}

hero_l, hero_r = st.columns([1, 1.25], gap="large")
with hero_l:
    md('<div class="hero-ar" lang="ar">تصنيف الكتب</div>'
       '<h1 class="hero-fr">Classification thématique de livres arabes</h1>'
       '<p class="hero-p">Des livres collectés sur safahat.org et une question : quelle représentation du texte '
       'aide le mieux cinq classifieurs à reconnaître le thème d\'un livre ? Cette interface rassemble le corpus, les méthodes '
       'et les résultats du projet.</p>')
with hero_r:
    if test.empty:
        st.warning("Aucun résultat chargé : voir la barre latérale.")
    else:
        mosaic.render(test)
        md('<div class="mosaic-cap">F1 en % sur 16 livres de test. La teinte identifie la méthode, l\'intensité la valeur '
           '(50 % = hasard).</div>')

total = sum(v for v in counts.values() if v)
ledger([(total, "livres collectés"), (8, "thèmes, deux par étudiant"), (4, "représentations du texte"),
        (len(CLASSIFIERS), "classifieurs comparés")])

section("Quatre étudiants, quatre méthodes", "Chaque étudiant a collecté ses livres et évalué sa représentation avec les mêmes cinq classifieurs.")
cols = st.columns(4, gap="medium")
for c, (s, info) in zip(cols, STUDENTS.items()):
    with c:
        th = "".join(f"<span dir='auto'>{t}</span>" for t in info["themes"])
        n = counts[s]
        ok = "" if REPOS[s].exists() else "<p style='color:#E0708A'>Dépôt introuvable.</p>"
        md(f'<div class="spine" style="--accent:{PALETTE[KEY[s]]}"><h4>{info["method"].split(" (")[0]}</h4>'
           f'<div class="who">S{s} · {info["name"]} · {n if n else "?"} livres</div><div class="themes">{th}</div>'
           f'<p>{info["contribution"]}</p>{ok}</div>')

section("Le corpus en un coup d'œil")
if not corpus.empty and corpus["n_tokens"].notna().any():
    c2 = corpus.dropna(subset=["n_tokens"])
    fig = go.Figure()
    for (s_, th), g in c2.groupby(["student", "theme_label"]):
        fig.add_box(y=g["n_tokens"], name=th, boxmean=True, marker_color=PALETTE[KEY[s_]], line=dict(width=1.4))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title="Mots par livre")
    show_chart(charts._layout(fig, "Longueur des livres", 360))
else:
    st.info("Statistiques de longueur indisponibles.")
for w in warns:
    st.warning(w)

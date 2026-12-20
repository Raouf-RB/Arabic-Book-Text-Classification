import pandas as pd
import streamlit as st
from collections import Counter

from components import charts
from components.sidebar import render_sidebar
from components.tables import html_table
from components.ui import (callout, definition_list, md, page_header, reader, reader_title, section, setup_page,
                           show_chart)
from config import PALETTE, STUDENTS
from utils import data_loader
from utils.content import PREPROCESSING_STEPS

setup_page("Corpus")
render_sidebar()
page_header("Corpus", "Les livres collectés sur safahat.org : filtrez par étudiant ou par thème, cherchez un titre, "
                      "puis ouvrez un livre pour lire son texte arabe et sa version prétraitée.")

corpus = data_loader.load_corpus_index()
avail = data_loader.corpus_availability()
KEY = {1: "wordcount", 2: "tfidf", 3: "word2vec", 4: "hybrid"}

with st.expander("Quels fichiers l'interface a-t-elle trouvés ?", expanded=corpus.empty):
    html_table(avail, muted=("Dépôt",))
    st.caption("Les textes complets ne sont pas versionnés dans tous les dépôts. L'interface montre ce qui existe "
               "localement et signale le reste.")
if corpus.empty:
    callout("Aucun corpus lisible. Vérifiez les chemins dans <b>interface/config.py</b> ou les variables d'environnement "
            "<b>NLP_S1_DIR … NLP_S4_DIR</b>.")
    st.stop()

c1, c2, c3 = st.columns([1.2, 1.6, 1.6], gap="medium")
with c1:
    studs = st.multiselect("Étudiants", list(STUDENTS), default=sorted(corpus["student"].unique()),
                           format_func=lambda s: f"S{s} · {STUDENTS[s]['name']}")
view = corpus[corpus["student"].isin(studs)]
with c2:
    themes = sorted(view["theme_label"].dropna().unique())
    sel = st.multiselect("Thèmes", themes, default=themes)
with c3:
    q = st.text_input("Rechercher un titre ou un auteur", "")
view = view[view["theme_label"].isin(sel)]
if q.strip():
    m = view["title"].fillna("").str.contains(q, case=False, regex=False) | \
        view["author"].fillna("").str.contains(q, case=False, regex=False)
    view = view[m]
md(f'<p style="color:#9CA5BD;margin:.6rem 0 0">{len(view)} livre(s)</p>')

tab_table, tab_book, tab_stats, tab_prep = st.tabs(["Liste", "Lire un livre", "Statistiques", "Prétraitement"])

with tab_table:
    cols = [c for c in ["student", "theme_label", "title", "author", "split", "n_chapters", "n_tokens", "url"] if c in view]
    t = view[cols].copy()
    t["student"] = t["student"].map(lambda s: f"S{s}")
    t = t.rename(columns={"student": "Étudiant", "theme_label": "Thème", "title": "Titre", "author": "Auteur",
                          "split": "Split", "n_chapters": "Chapitres", "n_tokens": "Mots", "url": "Lien"})
    num = {c: (lambda v: f"{int(v):,}".replace(",", " ")) for c in ("Chapitres", "Mots") if c in t}
    if t.empty:
        st.info("Aucun livre ne correspond aux filtres.")
    else:
        html_table(t, num=num, links=("Lien",), muted=("Split",), max_height=560)

with tab_book:
    if view.empty:
        st.info("Aucun livre ne correspond aux filtres.")
    else:
        v = view.reset_index(drop=True)
        i = st.selectbox("Livre", range(len(v)), format_func=lambda k: f"S{v.loc[k, 'student']} · {v.loc[k, 'title']}")
        row = v.loc[i]
        reader_title(row["title"])
        definition_list([
            ("Auteur", row.get("author") or "—"), ("Thème", row["theme_label"]),
            ("Étudiant", f"S{int(row['student'])} · {STUDENTS[int(row['student'])]['name']}"),
            ("Split", row.get("split") if isinstance(row.get("split"), str) else "indisponible"),
            ("Mots après prétraitement", f"{int(row['n_tokens']):,}".replace(",", " ") if pd.notna(row.get("n_tokens")) else "indisponible")])
        if isinstance(row.get("url"), str) and row["url"]:
            md(f'<p><a href="{row["url"]}" target="_blank" rel="noopener">Voir le livre sur safahat.org</a></p>')
        txt = data_loader.get_book_text(int(row["student"]), str(row["id"]))
        if txt["raw"] is None and txt["clean"] is None:
            callout(f"Le texte de ce livre n'est pas dans le dépôt de S{int(row['student'])} ({row['source']}).", "info")
        else:
            limit = st.slider("Caractères affichés", 500, 20000, 3000, step=500)
            a, b = st.tabs(["Texte original", "Texte prétraité"])
            with a:
                reader(txt["raw"], limit)
            with b:
                reader(txt["clean"], limit, "Texte prétraité indisponible.")
                if txt["tokens"]:
                    section("Mots les plus fréquents", "Après nettoyage et suppression des mots vides.")
                    top = pd.DataFrame(Counter(txt["tokens"]).most_common(15), columns=["Mot", "Occurrences"])
                    html_table(top, num={"Occurrences": lambda x: f"{int(x):,}".replace(",", " ")},
                               bars={"Occurrences": (0, float(top["Occurrences"].max()))})

with tab_stats:
    if view["n_tokens"].notna().any():
        a, b = st.columns(2, gap="large")
        with a:
            show_chart(charts.histogram(view.dropna(subset=["n_tokens"]), "n_tokens", "#8FB0FF",
                                        "Nombre de mots par livre", {"n_tokens": "Mots"}))
        with b:
            g = view.groupby(["student", "theme_label"]).agg(Livres=("id", "count"), Moyenne=("n_tokens", "mean"),
                                                             Minimum=("n_tokens", "min"), Maximum=("n_tokens", "max")).round(0).reset_index()
            g["student"] = g["student"].map(lambda s: f"S{s}")
            g = g.rename(columns={"student": "Étudiant", "theme_label": "Thème"})
            fmt = lambda v: f"{int(v):,}".replace(",", " ")
            html_table(g, num={"Livres": fmt, "Moyenne": fmt, "Minimum": fmt, "Maximum": fmt})
        if "split" in view and view["split"].notna().any():
            section("Répartition train / test")
            sp = view.groupby(["student", "theme_label", "split"]).size().unstack(fill_value=0).reset_index()
            sp["student"] = sp["student"].map(lambda s: f"S{s}")
            html_table(sp.rename(columns={"student": "Étudiant", "theme_label": "Thème"}),
                       num={c: str for c in sp.columns if c in ("train", "test")})
    else:
        st.info("Pas de comptage de mots pour cette sélection (texte absent des dépôts concernés).")

with tab_prep:
    section("Chaîne de prétraitement")
    md("<ol style='color:#ECE8DD;line-height:1.8;max-width:70ch'>" + "".join(f"<li>{s}</li>" for s in PREPROCESSING_STEPS) + "</ol>")

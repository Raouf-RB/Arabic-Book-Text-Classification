import streamlit as st

from components.ui import md
from config import PALETTE, REPOS, STUDENTS

NAV = [("app.py", "Accueil", "home"), ("pages/1_Corpus.py", "Corpus", "library_books"),
       ("pages/2_Methodes.py", "Méthodes", "functions"), ("pages/3_Resultats.py", "Résultats", "bar_chart"),
       ("pages/4_Comparaison.py", "Comparaison", "compare_arrows")]
DOT = {1: "wordcount", 2: "tfidf", 3: "word2vec", 4: "hybrid"}


def render_sidebar():
    with st.sidebar:
        md('<div class="brand"><div class="ar" lang="ar">تصنيف الكتب</div>'
           '<div class="fr">Classification thématique</div>'
           '<div class="sub">Livres arabes · Mini-projet NLP, Master 2 HPC</div></div>')
        failed = False
        for path, label, icon in NAV:
            try:
                st.page_link(path, label=label, icon=f":material/{icon}:")
            except Exception:
                failed = True
                break
        if failed:  # anciennes versions de Streamlit : on réaffiche la navigation native
            md("<style>[data-testid='stSidebarNav']{display:block !important}</style>")

        md('<div class="side-h">Équipe et méthodes</div>')
        rows = "".join(
            f'<div class="team-row"><i style="background:{PALETTE[DOT[s]]}"></i>'
            f'<span><b>{info["name"]}</b><br>{info["method"].split(" (")[0]}'
            f'{"" if REPOS[s].exists() else " · dépôt introuvable"}</span></div>'
            for s, info in STUDENTS.items())
        md(rows)

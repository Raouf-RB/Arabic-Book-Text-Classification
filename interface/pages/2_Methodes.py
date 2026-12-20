import pandas as pd
import streamlit as st

from components import charts
from components.sidebar import render_sidebar
from components.tables import html_table
from components.ui import (callout, chip, ledger, md, page_header, section, setup_page, show_chart, source_badge)
from config import CLASSIFIERS, PALETTE, REPRESENTATIONS, STUDENTS
from utils import integration
from utils.content import CLASSIFIER_INFO, CV_INTRO, CV_USAGE, METHODS
from utils.integration import fmt

setup_page("Méthodes")
render_sidebar()
page_header("Méthodes de représentation",
            "Comment un livre devient un vecteur : le principe de chaque méthode, ses paramètres, qui l'a réalisée et ce "
            "qu'elle donne sur le corpus de son auteur.")

df, extras, _ = integration.get_results()
test = df[df["protocol"] == "Test"] if not df.empty else df

tabs = st.tabs(["Word Count", "TF-IDF", "Word2Vec", "FastText et hybride"])
for tab, key in zip(tabs, ["wordcount", "tfidf", "word2vec", "hybrid"]):
    with tab:
        m = METHODS[key]
        s = m["student"]
        reps = ["fasttext", "hybrid"] if key == "hybrid" else (["word2vec", "word2vec_cbow"] if key == "word2vec" else [key])
        md(f'<div style="margin:1.2rem 0 .4rem">{chip(f"S{s} · " + STUDENTS[s]["name"], "plain", PALETTE[key])}'
           f'{chip(" / ".join(STUDENTS[s]["themes"]), "plain")}</div>')
        left, right = st.columns([1.15, 1], gap="large")
        with left:
            md(f'<h3 style="margin:.2rem 0 .6rem">{m["title"]}</h3><p style="color:#9CA5BD;font-size:1rem">{m["summary"]}</p>')
            st.latex(m["formula"])
        with right:
            md('<div class="pn-title">Paramètres</div>')
            html_table(pd.DataFrame(list(m["params"].items()), columns=["Élément", "Valeur"]), muted=("Élément",))
        section("Résultats sur le jeu de test")
        sub = test[test["representation"].isin(reps)] if not test.empty else test
        if sub.empty:
            callout("Résultats indisponibles pour cette méthode : fichier introuvable.")
            continue
        first = sub.iloc[0]
        dims = ", ".join(dict.fromkeys(f"{int(sub[sub.representation == r]['n_features'].iloc[0]):,}".replace(",", " ") for r in reps))
        ledger([(f"{int(first['n_train'])} / {int(first['n_test'])}", "livres train / test"), (dims, "dimensions du vecteur"),
                (fmt(sub["f1"].max()), "meilleure F1"), (fmt(sub["f1"].mean()), "F1 moyenne sur 5 classifieurs")])
        md("<div>" + "".join(source_badge(x) for x in sub["source"].unique()) + "</div>")
        for r in reps:
            d = sub[sub["representation"] == r]
            if len(reps) > 1:
                md(f'<h4 style="margin:1.4rem 0 .4rem">{REPRESENTATIONS[r]["label"]}</h4>')
            x, y = st.columns([1, 1.2], gap="large")
            with x:
                t = d[["model", "accuracy", "precision", "recall", "f1"]].copy()
                t["model"] = t["model"].astype(str)
                t = t.rename(columns={"model": "Classifieur", "accuracy": "Accuracy", "precision": "Precision",
                                      "recall": "Recall", "f1": "F1"})
                html_table(t, num={c: "{:.3f}".format for c in ("Accuracy", "Precision", "Recall", "F1")},
                           bars={"F1": (0, 1)})
            with y:
                show_chart(charts.metrics_by_classifier(d), key=f"m_{key}_{r}")
        arch = (extras.get(s) or {}).get("arch_compare") if key == "word2vec" else None
        if arch is not None:
            section("Skip-gram contre CBOW", "Même corpus, même découpage, mêmes classifieurs : seule l'architecture change. "
                    "Fichier de l'étudiant.")
            html_table(arch, num={c: "{:.3f}".format for c in arch.columns if c != "Classifieur"}, muted=())
        oov = (extras.get(s) or {}).get("oov")
        section("Mots hors vocabulaire (OOV)")
        if oov:
            parts = []
            if oov.get("vocabulary_size"):
                parts.append(f"Vocabulaire du train : <b>{oov['vocabulary_size']:,}</b> mots".replace(",", " "))
            if oov.get("oov_token_rate") is not None:
                parts.append(f"tokens du test hors vocabulaire : <b>{oov['oov_token_rate'] * 100:.2f} %</b>")
            if oov.get("oov_doc_mean") is not None:
                parts.append(f"taux moyen par livre : <b>{oov['oov_doc_mean'] * 100:.2f} %</b>")
            md("<p>" + " · ".join(parts) + f"</p><p style='color:#6F7894;font-size:.85rem'>{oov['source']}</p>")
        else:
            callout("Taux OOV indisponible : le dépôt de cet étudiant ne contient ni le vocabulaire ni les tokens.", "info")

section("Les cinq classifieurs")
html_table(pd.DataFrame({"Classifieur": CLASSIFIERS, "Implémentation scikit-learn": [CLASSIFIER_INFO[c] for c in CLASSIFIERS]}),
           muted=("Implémentation scikit-learn",))

section("Validation croisée", "Comment les classifieurs sont réglés et jugés avant le test final.")
cv_l, cv_r = st.columns([1, 1.3], gap="large")
with cv_l:
    md(f"<p>{CV_INTRO}</p>")
    rows = "".join('<div class="row"><span>Tour %d</span>%s</div>' % (i + 1, "".join(
        '<span class="f%s"></span>' % (" val" if j == i else "") for j in range(5))) for i in range(5))
    md(f'<div class="cv">{rows}</div><div class="cv-legend"><span><i style="background:#1D2743;border:1px solid #202A45"></i>entraînement</span>'
       '<span><i style="background:#E2B04A"></i>validation</span></div>')
with cv_r:
    md('<div class="pn-title">Usage par étudiant</div>')
    html_table(pd.DataFrame(CV_USAGE, columns=["Étudiant", "Configuration", "Rôle"]), muted=("Configuration",))

import pandas as pd
import streamlit as st

from components import charts
from components.sidebar import render_sidebar
from components.tables import html_table, results_table
from components.ui import (callout, chip, definition_list, md, page_header, section, setup_page, show_chart,
                           source_badge)
from config import CLASSIFIERS, PALETTE, REPRESENTATIONS, STUDENTS
from utils import integration

setup_page("Résultats")
render_sidebar()
page_header("Résultats", "Les cinq classifieurs sur chaque représentation : accuracy, precision, recall, F1 et matrices de "
                         "confusion, mesurés sur 16 livres de test par étudiant.")

df, extras, warns = integration.get_results()
if df.empty:
    callout("Aucun résultat disponible. " + " ".join(warns))
    st.stop()

test = df[df["protocol"] == "Test"].copy()
md("<p style='color:#9CA5BD;font-size:.9rem;margin:.2rem 0 1.2rem'>Une seule erreur sur 16 livres coûte 6,25 points d'accuracy : "
   "les écarts de quelques points ne sont pas significatifs.</p>")

f1, f2, f3 = st.columns([2, 2, 1], gap="medium")
with f1:
    reps = st.multiselect("Représentations", list(REPRESENTATIONS), default=list(REPRESENTATIONS),
                          format_func=lambda k: REPRESENTATIONS[k]["label"])
with f2:
    clfs = st.multiselect("Classifieurs", CLASSIFIERS, default=CLASSIFIERS)
with f3:
    metric = st.selectbox("Métrique", ["f1", "accuracy", "precision", "recall"],
                          format_func=lambda m: {"f1": "F1", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall"}[m])
view = test[test["representation"].isin(reps) & test["model"].isin(clfs)]
if view.empty:
    st.info("Choisissez au moins une représentation et un classifieur.")
    st.stop()

t_overview, t_detail, t_compare, t_best, t_table = st.tabs(
    ["Vue d'ensemble", "Détail et confusion", "Comparaisons", "Meilleur classifieur", "Tableau complet"])

with t_overview:
    show_chart(charts.heatmap(view, metric, "Représentation × classifieur"), key="ov_heat")
    md("<div>" + "".join(source_badge(s) for s in view["source"].unique()) + "</div>"
       "<p style='color:#6F7894;font-size:.85rem'>Sauvegardé : lu dans un fichier de résultats de l'étudiant. Recalculé : "
       "réévalué par l'interface avec les mêmes classifieurs et paramètres (l'étudiant n'a pas de fichier de résultats).</p>")

with t_detail:
    rep = st.selectbox("Représentation", reps, format_func=lambda k: REPRESENTATIONS[k]["label"], key="rep_detail")
    d = view[view["representation"] == rep].sort_values("model")
    s = int(d["student"].iloc[0])
    pos = d["positive_class"].iloc[0]
    md(f'<div style="margin:.4rem 0 1rem">{chip(f"S{s} · " + STUDENTS[s]["name"], "plain", PALETTE[rep])}'
       f'{source_badge(d["source"].iloc[0])}{chip("moyenne " + str(d["average"].iloc[0]), "plain")}'
       + (chip("classe positive : " + str(pos), "plain") if pos else "") + "</div>")
    show_chart(charts.metrics_by_classifier(d, "Les quatre métriques par classifieur"), key="det_bars")
    section("Matrices de confusion", "Lignes : classe réelle. Colonnes : classe prédite.")
    cols = st.columns(3, gap="medium")
    for i, (_, r) in enumerate(d.iterrows()):
        with cols[i % 3]:
            if r["confusion"] is not None:
                show_chart(charts.confusion_figure(r["confusion"], r["labels"], f"{r['model']} · accuracy {r['accuracy']:.3f}"),
                           key=f"cm_{rep}_{r['model']}")
            else:
                st.info(f"Matrice indisponible pour {r['model']}.")
    extra = extras.get(s, {})
    val = df[(df["student"] == s) & (df["protocol"] == "Validation")]
    if not val.empty:
        section("Jeu de validation", "22 livres d'entraînement, 12 de validation (fichier de l'étudiant).")
        v = results_table(val)[["Classifieur", "Accuracy", "Precision", "Recall", "F1"]]
        html_table(v, num={c: "{:.3f}".format for c in ("Accuracy", "Precision", "Recall", "F1")}, bars={"F1": (0, 1)})
    cv_df = (extra.get("cv_by_rep") or {}).get(rep, extra.get("cv") if rep == "word2vec" else None)
    if cv_df is not None:
        section("Validation croisée à 5 plis", "Fichier de l'étudiant.")
        cv = cv_df.copy()
        html_table(cv, num={c: "{:.3f}".format for c in cv.columns if c not in ("model", "n_folds")})

with t_compare:
    a, b = st.columns(2, gap="large")
    with a:
        show_chart(charts.grouped_bars(view, metric, "representation", "Entre représentations"), key="cmp1")
    with b:
        show_chart(charts.grouped_bars(view, metric, "model", "Entre classifieurs"), key="cmp2")

with t_best:
    best = integration.best_per_representation(view, metric)
    rows = []
    for rep_key, g in best.groupby("representation", observed=True):
        rows.append({"Représentation": REPRESENTATIONS[rep_key]["label"], "_k": rep_key,
                     "Meilleur(s) classifieur(s)": ", ".join(g["model"].astype(str)),
                     metric.upper(): float(g[metric].iloc[0]), "Ex æquo": len(g)})
    t = pd.DataFrame(rows)
    colors = {r["Représentation"]: PALETTE[r["_k"]] for r in rows}
    html_table(t.drop(columns="_k"), num={metric.upper(): "{:.3f}".format, "Ex æquo": str}, bars={metric.upper(): (0, 1)},
               dot_col="Représentation", dot_colors=colors)
    section("Moyenne sur les classifieurs retenus")
    show_chart(charts.mean_with_spread(view, metric), key="best_mean")
    top = view.groupby("representation", observed=True)[metric].mean().sort_values(ascending=False)
    callout(f"Avec cette métrique, <b>{REPRESENTATIONS[top.index[0]]['label']}</b> a la moyenne la plus élevée "
            f"({top.iloc[0] * 100:.1f} %). Ce n'est <b>pas une preuve de supériorité</b> : les corpus diffèrent, le test "
            "compte 16 livres et plusieurs méthodes atteignent ou frôlent 100 %. Voir la page Comparaison.", "info")

with t_table:
    tbl = results_table(view)
    cols = ["Représentation", "Étudiant", "Classifieur", "Origine", "Accuracy", "Precision", "Recall", "F1", "Moyenne P/R/F1"]
    tbl = tbl[cols].copy()
    csv_bytes = tbl.to_csv(index=False).encode("utf-8-sig")
    tbl["Origine"] = tbl["Origine"].map(source_badge)
    html_table(tbl, num={c: "{:.4f}".format for c in ("Accuracy", "Precision", "Recall", "F1")}, bars={"F1": (0, 1)},
               muted=("Étudiant", "Moyenne P/R/F1"), max_height=560, raw=("Origine",))
    srcs = set(view["source"])
    leg = ""
    if "sauvegardé" in srcs:
        leg += (source_badge("sauvegardé") + "<span><b>Origine : sauvegardé</b>. Valeurs lues telles quelles dans un fichier "
                "de résultats produit par l'étudiant (dossier <b>results/</b> de son dépôt).</span>")
    if "recalculé" in srcs:
        leg += (source_badge("recalculé") + "<span><b>Origine : recalculé</b>. L'étudiant n'a pas de fichier de résultats : "
                "l'interface a réévalué ses modèles avec les mêmes classifieurs et paramètres.</span>")
    md('<div class="legend">' + leg + "</div>")
    st.download_button("Télécharger en CSV", csv_bytes, "resultats_test.csv", "text/csv")

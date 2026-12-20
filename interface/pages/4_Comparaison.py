import pandas as pd
import streamlit as st

from components import charts
from components.sidebar import render_sidebar
from components.tables import html_table, wilson_interval
from components.ui import callout, md, page_header, section, setup_page, show_chart
from config import PALETTE, REPRESENTATIONS, STUDENTS
from utils import integration
from utils.content import METHODS

setup_page("Comparaison")
render_sidebar()
page_header("Analyse comparative", "Ce que les chiffres permettent de dire sur les représentations testées, et ce qu'ils ne "
                                   "permettent pas de dire.")

df, extras, warns = integration.get_results()
if df.empty:
    callout("Aucun résultat disponible.")
    st.stop()
test = df[df["protocol"] == "Test"].copy()
md("<div style='height:.6rem'></div>")

t1, t2, t3, t4 = st.tabs(["Performance globale", "Forces et limites", "Problème OOV", "Conclusions"])
pct = lambda v: f"{v * 100:.1f} %"

# ------------------------------------------------------------------ performance globale
with t1:
    g = test.groupby("representation", observed=True).agg(
        acc_moy=("accuracy", "mean"), f1_moy=("f1", "mean"), f1_min=("f1", "min"), f1_max=("f1", "max"),
        n_test=("n_test", "first")).reset_index()
    rows = []
    for _, r in g.iterrows():
        best_acc = float(test[test["representation"] == r["representation"]]["accuracy"].max())
        n = int(r["n_test"])
        lo, hi = wilson_interval(round(best_acc * n), n)
        rows.append({"Représentation": REPRESENTATIONS[r["representation"]]["label"], "_k": r["representation"],
                     "Étudiant": f"S{REPRESENTATIONS[r['representation']]['student']}",
                     "Accuracy moyenne": r["acc_moy"], "F1 moyenne": r["f1_moy"], "F1 min": r["f1_min"], "F1 max": r["f1_max"],
                     "Meilleure accuracy": best_acc, "IC 95 %": f"{lo * 100:.0f} à {hi * 100:.0f} %"})
    summary = pd.DataFrame(rows)
    a, b = st.columns(2, gap="large")
    with a:
        show_chart(charts.mean_with_spread(test, "f1", "F1 moyenne ± écart-type"), key="g_f1")
    with b:
        show_chart(charts.mean_with_spread(test, "accuracy", "Accuracy moyenne ± écart-type"), key="g_acc")
    colors = {r["Représentation"]: PALETTE[r["_k"]] for r in rows}
    html_table(summary.drop(columns="_k"),
               num={c: "{:.3f}".format for c in ("Accuracy moyenne", "F1 moyenne", "F1 min", "F1 max", "Meilleure accuracy")},
               bars={"F1 moyenne": (0, 1)}, dot_col="Représentation", dot_colors=colors, muted=("Étudiant", "IC 95 %"))
    st.caption("IC 95 % : intervalle de Wilson sur la meilleure accuracy, pour 16 livres de test. Sa largeur, de l'ordre de "
               "±20 points, montre que des représentations proches ne se distinguent pas statistiquement.")

    section("Écarts à une représentation de référence", "F1 de chaque représentation moins celle de la référence, classifieur par classifieur, en points.")
    ref = st.selectbox("Référence", list(REPRESENTATIONS), index=0, format_func=lambda k: REPRESENTATIONS[k]["label"])
    base = test[test["representation"] == ref].assign(model=lambda d: d["model"].astype(str)).set_index("model")["f1"]
    diff = test.assign(ref=test["model"].astype(str).map(base).astype(float))
    diff["Écart"] = (diff["f1"] - diff["ref"]) * 100
    pv = diff[diff["representation"] != ref].pivot_table(index="model", columns="rep_label", values="Écart", observed=True)
    if pv.empty:
        st.info("Pas d'autre représentation à comparer.")
    else:
        pv = pv.reset_index().rename(columns={"model": "Classifieur"})
        pv["Classifieur"] = pv["Classifieur"].astype(str)
        html_table(pv, num={c: "{:+.1f}".format for c in pv.columns if c != "Classifieur"})

# ------------------------------------------------------------------ forces et limites
with t2:
    st.caption("Caractéristiques de chaque méthode d'après son principe et son implémentation, indépendamment des scores.")
    cols = st.columns(2, gap="medium")
    for i, key in enumerate(["wordcount", "tfidf", "word2vec", "hybrid"]):
        m = METHODS[key]
        with cols[i % 2]:
            md(f'<div class="spine" style="--accent:{PALETTE[key]};margin-bottom:1rem"><h4>{m["title"]}</h4>'
               '<div class="pn-title" style="margin-top:.8rem">Forces</div><ul style="margin:0;padding-left:1.1rem">'
               + "".join(f"<li style='color:#9CA5BD;font-size:.9rem'>{x}</li>" for x in m["strengths"]) +
               '</ul><div class="pn-title" style="margin-top:.8rem">Limites</div><ul style="margin:0;padding-left:1.1rem">'
               + "".join(f"<li style='color:#9CA5BD;font-size:.9rem'>{x}</li>" for x in m["limits"]) + "</ul></div>")

# ------------------------------------------------------------------ OOV
with t3:
    md('<p style="max-width:70ch">Un mot <b>OOV</b> (hors vocabulaire) est un mot du test absent du vocabulaire appris sur le train. '
       "En arabe, la flexion et les clitiques (articles, prépositions, pronoms collés au mot) multiplient les formes de surface : "
       "beaucoup de formes du test n'ont jamais été vues. Word Count, TF-IDF et Word2Vec ignorent ces mots. FastText les "
       "décompose en n-grammes de caractères et peut leur donner un vecteur.</p>")
    oov_rows = []
    REP = {1: "wordcount", 2: "tfidf", 3: "word2vec", 4: "hybrid"}
    NAME = {1: "Word Count", 2: "TF-IDF", 3: "Word2Vec", 4: "FastText / Hybride"}
    for s_ in (1, 2, 3, 4):
        o = (extras.get(s_) or {}).get("oov")
        oov_rows.append({"Représentation": NAME[s_], "_k": REP[s_], "Étudiant": f"S{s_}",
                         "Vocabulaire du train": o.get("vocabulary_size") if o else None,
                         "Tokens du test hors vocabulaire (%)": (o["oov_token_rate"] * 100) if o and o.get("oov_token_rate") is not None else None,
                         "OOV moyen par livre (%)": (o["oov_doc_mean"] * 100) if o and o.get("oov_doc_mean") is not None else None,
                         "Origine": o["source"] if o else "indisponible : fichier prétraité absent en local et aucun instantané (voir tools/compute_oov.py)"})
    odf = pd.DataFrame(oov_rows)
    ocol = {r["Représentation"]: PALETTE[r["_k"]] for r in oov_rows}
    f2 = lambda v: f"{v:.2f}"
    html_table(odf.drop(columns="_k"), num={"Vocabulaire du train": lambda v: f"{int(v):,}".replace(",", " "),
                                           "Tokens du test hors vocabulaire (%)": f2, "OOV moyen par livre (%)": f2},
               dot_col="Représentation", dot_colors=ocol, muted=("Étudiant", "Origine"))
    chart_rows = [{"label": f"{r['Représentation']} ({r['Étudiant']})", "color": PALETTE[r["_k"]],
                   "value": r["OOV moyen par livre (%)"] / 100}
                  for r in oov_rows if r["OOV moyen par livre (%)"] is not None]
    md("<div style='height:1rem'></div>")
    if chart_rows:
        show_chart(charts.oov_bars(chart_rows, "Taux OOV moyen par livre, jeu de test"), key="oov")
    missing = [r["Étudiant"] for r in oov_rows if r["OOV moyen par livre (%)"] is None]
    if missing:
        callout("Taux OOV indisponible pour " + ", ".join(missing) + " : leur fichier prétraité (<b>data/processed/…</b>) n'est pas "
                "versionné sur GitHub. Pour le renseigner, l'étudiant concerné lance "
                "<b>python interface/tools/compute_oov.py</b> sur son poste, puis commite le fichier créé dans "
                "<b>interface/oov_snapshots/</b>.", "info")
    callout("<b>Définitions.</b> Le vocabulaire est l'ensemble des tokens du train. « OOV moyen par livre » : moyenne, sur les "
            "livres du test, de la part de tokens absents de ce vocabulaire (définition de S3). « Tokens du test hors vocabulaire » : "
            "part globale sur l'ensemble du test. Ces valeurs sont calculées par l'interface à partir des fichiers prétraités des "
            "étudiants (sauf S3 en l'absence de ce fichier : valeur de son CSV). Le prétraitement peut différer d'un étudiant à "
            "l'autre : les taux ne se comparent qu'à titre indicatif.", "info")
    section("Ce que montrent les résultats de S4, et ce qu'ils ne montrent pas")
    s4 = test[test["student"] == 4]
    if not s4.empty:
        show_chart(charts.grouped_bars(s4, "accuracy", "representation", "S4 : FastText seul et hybride"), key="s4")
    if not s4.empty:
        n_ft = int((s4[s4["representation"] == "fasttext"]["accuracy"] >= 0.9999).sum())
        n_hy = int((s4[s4["representation"] == "hybrid"]["accuracy"] >= 0.9999).sum())
        weak = s4[s4["accuracy"] < 0.9999]
        weak_txt = ", ".join(f"{r['model']} avec {REPRESENTATIONS[r['representation']]['label'].split(' (')[0]} ({r['accuracy'] * 100:.1f} %)"
                             for _, r in weak.iterrows()) or "aucun"
        callout(f"<b>Ce que les résultats montrent.</b> Sur 16 livres de test, FastText seul obtient 100 % d'accuracy avec {n_ft} classifieur(s) "
                f"sur 5 et l'hybride avec {n_hy} sur 5 (moins de 100 % : {weak_txt}).", "info")
    callout("<b>Ce qu'ils ne montrent pas.</b> Le dépôt de S4 (fastText.MD) affirme que FastText résout le problème OOV grâce aux "
            "n-grammes de caractères : c'est un argument de conception. Aucun résultat ne le mesure : S4 n'a évalué que FastText et "
            "l'hybride (TF-IDF + FastText), jamais une représentation sans sous-mots sur ses livres, et il ne sauvegarde pas de taux OOV. "
            "Un score de 100 % sur 16 livres ne permet donc pas d'attribuer le résultat aux sous-mots. "
            "Pour le vérifier : évaluer Word2Vec ou TF-IDF seul sur les mêmes livres et le même découpage, et mesurer le taux OOV "
            "(onglet ci-dessus).")

# ------------------------------------------------------------------ conclusions
with t4:
    best_rep = test.groupby("representation", observed=True)["f1"].mean().sort_values(ascending=False)
    section("Constats chiffrés", "Jeu de test, moyenne sur les cinq classifieurs.")
    rows = [{"Représentation": REPRESENTATIONS[k]["label"], "_k": k,
             "Étudiant": f"S{REPRESENTATIONS[k]['student']}",
             "Thèmes": " / ".join(STUDENTS[REPRESENTATIONS[k]["student"]]["themes"]), "F1 moyenne": float(v)}
            for k, v in best_rep.items()]
    ct = pd.DataFrame(rows)
    html_table(ct.drop(columns="_k"), num={"F1 moyenne": pct}, bars={"F1 moyenne": (0, 1)}, dot_col="Représentation",
               dot_colors={r["Représentation"]: PALETTE[r["_k"]] for r in rows}, muted=("Étudiant", "Thèmes"))
    mx = test.groupby("representation", observed=True)["accuracy"].max()
    _sv = sorted({int(s_) for s_ in df[df["source"] == "sauvegardé"]["student"]})
    _rc = sorted({int(s_) for s_ in df[df["source"] == "recalculé"]["student"]})
    src_note = ("<li>Les résultats de " + ", ".join(f"S{x}" for x in _sv) + " sont lus dans leurs fichiers de résultats"
                + ("; ceux de " + ", ".join(f"S{x}" for x in _rc) + " sont recalculés par l'interface avec les mêmes classifieurs." if _rc else ".")
                + "</li>")
    a, b = st.columns(2, gap="large")
    with a:
        md('<div class="panel"><h4>Ce qui est établi</h4><ul>'
           "<li>Meilleure accuracy par représentation : " + ", ".join(f"{REPRESENTATIONS[k]['label']} {v * 100:.1f} %" for k, v in mx.items())
           + ". Le hasard donne 50 % (deux thèmes équilibrés).</li>"
           "<li>Les écarts entre classifieurs d'une même représentation tiennent souvent à une ou deux erreurs de classement.</li>"
           + src_note + "</ul></div>")
    with b:
        md('<div class="panel"><h4>Ce qui n\'est pas établi</h4><ul>'
           "<li>Ces chiffres ne suffisent pas à classer les méthodes : chaque étudiant a évalué ses propres livres.</li>"
           "<li>L'apport de FastText contre l'OOV n'est pas mesuré (voir l'onglet Problème OOV).</li>"
           "<li>Avec 16 livres de test, les intervalles de confiance se chevauchent largement.</li></ul></div>")
    md("<div style='height:1rem'></div>")
    callout("<b>Pour conclure proprement</b> : réévaluer toutes les représentations sur un jeu de livres commun avec le même découpage, "
            "puis les comparer, par exemple avec une validation croisée répétée et un test de significativité.", "info")
    for w in warns:
        st.warning(w)

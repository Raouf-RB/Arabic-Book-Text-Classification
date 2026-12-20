"""Briques d'interface : page, en-têtes, registre, pastilles, encadrés, texte arabe."""
from __future__ import annotations

import html
import re

import streamlit as st

from config import ASSETS_DIR, PALETTE


def setup_page(title: str, icon: str = "📚"):
    st.set_page_config(page_title=f"{title} · Classification des livres arabes", page_icon=icon, layout="wide",
                       initial_sidebar_state="expanded")
    css = (ASSETS_DIR / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _new_api() -> bool:
    """Streamlit >= 1.50 : width="stretch" remplace use_container_width."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        return (major, minor) >= (1, 50)
    except Exception:
        return False


def show_chart(fig, key: str | None = None):
    if _new_api():
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
    else:
        st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})


def show_df(df, **kw):
    """Réservé aux cas où un tableau interactif est indispensable ; sinon utiliser html_table."""
    if _new_api():
        st.dataframe(df, width="stretch", **kw)
    else:
        st.dataframe(df, use_container_width=True, **kw)


def md(html_str: str):
    st.markdown(html_str, unsafe_allow_html=True)


def page_header(title: str, lead: str | None = None):
    md(f'<div class="ph"><h1>{html.escape(title)}</h1>' + (f'<p class="lead">{lead}</p>' if lead else "") + "</div>")


def section(title: str, sub: str | None = None):
    md(f'<div class="sec"><h2>{html.escape(title)}</h2>' + (f"<p>{sub}</p>" if sub else "") + "</div>")


def ledger(items: list[tuple[object, str]]):
    cells = "".join(f'<div><div class="v">{html.escape(str(v))}</div><div class="l">{html.escape(l)}</div></div>'
                    for v, l in items)
    md(f'<div class="ledger">{cells}</div>')


def chip(text: str, kind: str = "plain", color: str | None = None) -> str:
    dot = f'<i style="background:{color}"></i>' if color else ""
    return f'<span class="chip {kind}">{dot}{html.escape(text)}</span>'


def source_badge(source: str | None) -> str:
    if source == "sauvegardé":
        return chip("sauvegardé", "saved")
    if source == "recalculé":
        return chip("recalculé", "recomputed")
    return chip("indisponible", "missing")


def rep_chip(rep_key: str, label: str) -> str:
    return chip(label, "plain", PALETTE.get(rep_key))


def callout(text_html: str, tone: str = "caution"):
    cls = "callout info" if tone == "info" else "callout"
    text_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text_html)  # tolère le gras en markdown
    md(f'<div class="{cls}">{text_html}</div>')


def definition_list(pairs: list[tuple[str, str]]):
    body = "".join(f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(str(v))}</dd></div>" for k, v in pairs)
    md(f'<dl class="dl">{body}</dl>')


def reader(text: str | None, limit: int = 3000, empty: str = "Texte indisponible dans le dépôt de cet étudiant."):
    if not text:
        callout(empty, "info")
        return
    body = html.escape(text[:limit]).replace("\n", "<br>")
    more = (f"<br><span style='color:#6F7894;font-family:var(--sans);font-size:.85rem'>… {len(text) - limit:,} "
            "caractères non affichés</span>") if len(text) > limit else ""
    md(f'<div class="reader" lang="ar">{body}{more}</div>')


def reader_title(text: str | None):
    if text:
        md(f'<div class="reader-title" lang="ar">{html.escape(text)}</div>')

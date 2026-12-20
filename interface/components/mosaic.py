"""Mosaïque F1 : une tuile par (classifieur × représentation), teinte = méthode, intensité = F1."""
from __future__ import annotations

import html

import pandas as pd

from components.ui import md
from config import CLASSIFIERS, PALETTE, REPRESENTATIONS

SHORT = {"wordcount": "Word Count", "tfidf": "TF-IDF", "word2vec": "W2V Skip-gram", "word2vec_cbow": "W2V CBOW", "fasttext": "FastText", "hybrid": "Hybride"}


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a:.2f})"


def render(test: pd.DataFrame, metric: str = "f1"):
    reps = [r for r in REPRESENTATIONS if r in set(test["representation"])]
    if not reps:
        return
    cols = f"grid-template-columns: 8.2rem repeat({len(reps)}, minmax(0,1fr));"
    out = [f'<div class="mosaic" style="{cols}"><div></div>']
    out += [f'<div class="h"><i style="background:{PALETTE[r]}"></i>{html.escape(SHORT[r])}</div>' for r in reps]
    for clf in CLASSIFIERS:
        out.append(f'<div class="r">{html.escape(clf)}</div>')
        for r in reps:
            d = test[(test["representation"] == r) & (test["model"].astype(str) == clf)]
            if d.empty:
                out.append('<div class="t none">–</div>')
                continue
            v = float(d[metric].iloc[0])
            k = max(0.0, min(1.0, (v - 0.5) / 0.5))
            alpha = 0.14 + 0.72 * k
            fg = "#0E1322" if alpha > 0.55 else "#ECE8DD"
            tip = f"{SHORT[r]} · {clf} : {metric.upper()} = {v:.4f}"
            out.append(f'<div class="t" title="{html.escape(tip)}" style="background:{_rgba(PALETTE[r], alpha)};color:{fg}">{v * 100:.0f}</div>')
    out.append("</div>")
    md("".join(out))

"""Genera las figuras del póster y convierte docs/results.md en poster_v1.pdf (raíz del proyecto).

Las series de las figuras se extraen de las salidas Plotly ya guardadas en el
notebook, por lo que no hace falta volver a ejecutar el pipeline.

Dependencias: pip install -r docs/requirements.txt  (Google Chrome instalado).
Uso:          python docs/build_poster.py [--figures-only]
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DOCS = Path(__file__).resolve().parent
NOTEBOOK = DOCS.parent / "notebooks" / "quantitative-alpha-sp500-xgboost.ipynb"
FIGS = DOCS / "figures"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

BROWN, TAN, GREEN, BLUE, RED, GREY = "#8B5A2B", "#E0A85A", "#9CCB7B", "#2B6CB0", "#C0392B", "#555555"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})

# (celda, índice de salida) de cada gráfico Plotly usado
PLOTLY_OUTPUTS = {"sectores": (8, 0), "voo_base": (6, 2), "importancia": (18, 2), "equity_final": (24, 2)}


def load_plotly():
    nb = json.loads(NOTEBOOK.read_text())
    decoder = json.JSONDecoder()
    figs = {}
    for name, (cell, out) in PLOTLY_OUTPUTS.items():
        html = "".join(nb["cells"][cell]["outputs"][out]["data"]["text/html"])
        start = re.search(r'Plotly\.newPlot\(\s*"[^"]+",\s*', html).end()
        traces, _ = decoder.raw_decode(html, start)
        figs[name] = traces
    return figs


def dates(x):
    return [np.datetime64(v[:10]) for v in x]


def box(ax, xy, w, h, text, color, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc=color, ec=BROWN, lw=1.2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=GREY, lw=1.4))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.3, 11)
    ax.axis("off")
    stages = [
        ("Zona 1 · Ingesta (Yahoo Finance)\n100 acciones S&P 500 + VOO + ^VIX · 2018–2026", TAN),
        ("Zona 2 · Ingeniería de variables\n16 variables estacionarias + 2 targets (7d / 21d)", TAN),
        ("Zona 3 · Split cronológico 80/20 + embargo\nXGBoost Classifier  +  XGBoost Regressor", GREEN),
        ("Filtro dual de convicción\nProb ≥ 0.58  y  Alpha predicho > 0", GREEN),
        ("Zona 4 · Ranking Top-5 (Prob × Alpha)\nStop-loss −5% · VIX ≤ 32 · comisión 0.10%/lado", "#F2E3A0"),
        ("Experimento final fuera de muestra\nCON Tech (100)  vs  SIN Tech (75)  vs  VOO", "#F2E3A0"),
    ]
    h, gap, top = 1.35, 0.5, 10.6
    for i, (text, color) in enumerate(stages):
        y = top - i * (h + gap) - h
        box(ax, (0.4, y), 9.2, h, text, color, fs=10.5)
        if i < len(stages) - 1:
            arrow(ax, (5, y - 0.03), (5, y - gap + 0.03))
    fig.savefig(FIGS / "fig1_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_sectors(figs):
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    palette = {"Technology": RED, "Communication": "#E67E22", "Consumer_Cyclical": "#8E44AD",
               "Financials": BLUE, "Healthcare": "#16A085", "Industrials": "#7F8C8D",
               "Consumer_Defensive": "#A0522D", "Energy_Materials_Utils": "#BDB76B"}
    for t in figs["sectores"]:
        lw = 2.4 if t["name"] == "Technology" else 1.2
        ax.plot(dates(t["x"]), t["y"], label=t["name"].replace("_", " "), lw=lw, color=palette[t["name"]])
    voo = figs["voo_base"][1]
    ax.plot(dates(voo["x"]), np.array(voo["y"]) / 10, color="black", lw=2.2, ls="--", label="VOO (S&P 500)")
    ax.set_ylabel("Índice (base 100 = 2018-01-02)")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.savefig(FIGS / "fig2_sectores.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_split():
    fig, ax = plt.subplots(figsize=(7.2, 1.5))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 4)
    ax.add_patch(FancyBboxPatch((1, 1.4), 79.5, 1.3, boxstyle="square", fc=GREEN, ec=BROWN))
    ax.add_patch(FancyBboxPatch((80.5, 1.4), 1.5, 1.3, boxstyle="square", fc="#BBBBBB", ec=BROWN))
    ax.add_patch(FancyBboxPatch((82, 1.4), 17, 1.3, boxstyle="square", fc=TAN, ec=BROWN))
    ax.text(40, 2.05, "TRAIN · 176,300 filas", ha="center", va="center", fontweight="bold")
    ax.text(90.5, 2.05, "TEST · 44,300", ha="center", va="center", fontweight="bold", fontsize=9)
    ax.text(81.2, 3.3, "embargo\n(7 sesiones)", ha="center", fontsize=8.5, color=GREY)
    ax.text(1, 0.9, "2018-01-30", fontsize=9)
    ax.text(79, 0.9, "→ 2025-02-03", fontsize=9, ha="right")
    ax.text(82, 0.35, "2025-02-12 → 2026-11-16", fontsize=9, ha="left")
    fig.savefig(FIGS / "fig3_split.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_importance(figs):
    clf, reg = figs["importancia"]
    order = np.argsort(clf["x"])
    names = np.array(clf["y"])[order]
    reg_vals = dict(zip(reg["y"], reg["x"]))
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    ax.barh(y - 0.2, np.array(clf["x"])[order] * 100, 0.4, color=BLUE, label="Classifier")
    ax.barh(y + 0.2, [reg_vals[n] * 100 for n in names], 0.4, color=TAN, label="Regressor")
    ax.set_yticks(y, names, fontsize=10)
    ax.set_xlabel("Importancia relativa (%)")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIGS / "fig4_importancia.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_equity(figs):
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    styles = {"CON TECH": (RED, "-"), "SIN TECH": (GREEN, "-"), "VOO": ("black", "--")}
    for t in figs["equity_final"]:
        key = next(k for k in styles if k in t["name"])
        color, ls = styles[key]
        label = t["name"].replace("Modelo Dual ", "Dual ").replace("Benchmark ", "")
        ax.plot(dates(t["x"]), t["y"], color=color, ls=ls, lw=2.2, label=label)
    ax.axhline(10000, color=GREY, lw=0.8)
    ax.set_ylabel("Capital (USD)")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIGS / "fig5_equity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_figures():
    FIGS.mkdir(exist_ok=True)
    figs = load_plotly()
    fig_pipeline()
    fig_sectors(figs)
    fig_split()
    fig_importance(figs)
    fig_equity(figs)


def build_pdf():
    body = markdown.markdown((DOCS / "results.md").read_text(), extensions=["md_in_html", "tables"])
    css = (DOCS / "poster.css").read_text()
    html = f'<!doctype html><html lang="es"><head><meta charset="utf-8"><style>{css}</style></head><body>{body}</body></html>'
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "poster.html"
        page.write_text(html)
        # file:// necesita rutas absolutas para las imágenes
        page.write_text(html.replace('src="figures/', f'src="{FIGS.as_uri()}/'))
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={DOCS.parent / 'poster_v1.pdf'}", page.as_uri()], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    build_figures()
    if "--figures-only" not in sys.argv:
        build_pdf()

"""Genera el póster v2 (resultados de la Zona 5, walk-forward) y lo exporta a poster_v2.pdf en la raíz.

Las figuras y las cifras de las tablas del póster se leen de los CSV `05_*` que produce el notebook
(carpeta output/04_Graficas_y_Tablas), por lo que hay que ejecutar antes el notebook.

Dependencias: pip install -r docs/requirements.txt  (Google Chrome instalado).
Uso:          python docs/build_poster_v2.py [--figures-only]
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_poster import BLUE, BROWN, CHROME, GREEN, GREY, RED, TAN, arrow, box  # noqa: E402

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
RES = ROOT / "output" / "04_Graficas_y_Tablas"
FIGS = DOCS / "figures_v2"


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    stages = [
        ("Zona 1 · Ingesta (Yahoo Finance)\n100 acciones S&P 500 + VOO + ^VIX · 2018–2026", TAN),
        ("Zona 2 · 16 variables estacionarias\n+ objetivos duales a 7 sesiones", TAN),
        ("Zona 3 · Split 80/20 + embargo\nXGBoost Classifier + XGBoost Regressor", GREEN),
        ("Zona 4 · Top-5, stop-loss −5 %, VIX ≤ 32\nExperimento inicial de corte único", "#F2E3A0"),
        ("Zona 5 · Walk-forward (24 ventanas trimestrales)\nStop con trayectoria diaria + baselines", "#F2B8A0"),
        ("Pruebas de significancia\nIC · bootstrap · alpha · Monte Carlo", "#F2B8A0"),
    ]
    h, gap, top = 1.4, 0.55, 11.7
    for i, (text, color) in enumerate(stages):
        y = top - i * (h + gap) - h
        box(ax, (0.4, y), 9.2, h, text, color, fs=10.5)
        if i < len(stages) - 1:
            arrow(ax, (5, y - 0.03), (5, y - gap + 0.03))
    fig.savefig(FIGS / "fig1_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_equity():
    c = pd.read_csv(RES / "05_wf_curvas_capital.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    series = [("TODOS", "Dual (liquidez VOO)", RED, "-", 2, "Dual con Tech (stop de trayectoria)"),
              ("SIN_TECH", "Dual (liquidez VOO)", BLUE, "-", 2, "Dual sin Tech (stop de trayectoria)"),
              ("SIN_TECH", "Dual con piso (Zona 4, optimista)", "#7FA7D6", ":", 1.5, "Dual sin Tech con piso (optimista)"),
              ("SIN_TECH", "VOO", "black", "--", 2, "VOO")]
    for uni, nombre, color, ls, lw, label in series:
        d = c[(c["Universo"] == uni) & (c["Serie"] == nombre)]
        ax.plot(d["date"], d["capital"], color=color, ls=ls, lw=lw, label=label)
    ax.axhline(10000, color=GREY, lw=0.8)
    ax.set_ylabel("Capital (USD)")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(FIGS / "fig_equity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_figures():
    FIGS.mkdir(exist_ok=True)
    fig_pipeline()
    fig_equity()
    # Figura de sensibilidad a la semilla generada para el escrito (escrito/make_figures.py)
    shutil.copy(ROOT / "escrito" / "figures" / "fig_semillas.png", FIGS / "fig_semillas.png")


def build_pdf():
    body = markdown.markdown((DOCS / "poster_v2.md").read_text(), extensions=["md_in_html", "tables"])
    css = (DOCS / "poster_v2.css").read_text()
    html = f'<!doctype html><html lang="es"><head><meta charset="utf-8"><style>{css}</style></head><body>{body}</body></html>'
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "poster.html"
        page.write_text(html.replace('src="figures_v2/', f'src="{FIGS.as_uri()}/'))
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={ROOT / 'poster_v2.pdf'}", page.as_uri()], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    build_figures()
    if "--figures-only" not in sys.argv:
        build_pdf()

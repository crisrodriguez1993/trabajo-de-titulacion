"""Genera el póster v2 (resultados de la Zona 5, walk-forward) en español o inglés.

Las figuras y las cifras se leen de los CSV `05_*` que produce el notebook (output/04_Graficas_y_Tablas),
por lo que hay que ejecutar antes el notebook.

Salidas (raíz del proyecto):  poster_v2.pdf (español)  |  poster_v2_english.pdf (inglés)

Dependencias: pip install -r docs/requirements.txt  (Google Chrome instalado).
Uso:          python docs/build_poster_v2.py [--lang es|en] [--figures-only]
"""
import argparse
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_poster import BLUE, CHROME, GREEN, GREY, RED, TAN, arrow, box  # noqa: E402

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
RES = ROOT / "output" / "04_Graficas_y_Tablas"
REPORTADO = {"TODOS": 37.81, "SIN_TECH": 77.41}  # cifras publicadas por la Celda 4B original (Colab, piso -5 %, semilla 42)
VOO_CORTE_UNICO = 27.61

IDIOMAS = {
    "es": {
        "md": "poster_v2.md", "figs": "figures_v2", "pdf": "poster_v2.pdf", "lang": "es",
        "pipeline": [
            ("Zona 1 · Ingesta (Yahoo Finance)\n100 acciones S&P 500 + VOO + ^VIX · 2018–2026", TAN),
            ("Zona 2 · 16 variables estacionarias\n+ objetivos duales a 7 sesiones", TAN),
            ("Zona 3 · Split 80/20 + embargo\nXGBoost Classifier + XGBoost Regressor", GREEN),
            ("Zona 4 · Top-5, stop-loss −5 %, VIX ≤ 32\nExperimento inicial de corte único", "#F2E3A0"),
            ("Zona 5 · Walk-forward (24 ventanas trimestrales)\nStop con trayectoria diaria + baselines", "#F2B8A0"),
            ("Pruebas de significancia\nIC · bootstrap · alpha · Monte Carlo", "#F2B8A0"),
        ],
        "eq_series": {"dual_con": "Dual con Tech (stop de trayectoria)", "dual_sin": "Dual sin Tech (stop de trayectoria)",
                      "piso": "Dual sin Tech con piso (optimista)"},
        "ylabel_cap": "Capital (USD)", "ylabel_seed": "Retorno total fuera de muestra (%)",
        "ticks": ["Piso", "Trayectoria"], "unis": {"TODOS": "Con Tech (100)", "SIN_TECH": "Sin Tech (75)"},
        "seed_labels": ["Piso -5 % (notebook)", "Stop con trayectoria", "Cifra publicada", "VOO (+27.6 %)"],
    },
    "en": {
        "md": "poster_v2_english.md", "figs": "figures_v2_en", "pdf": "poster_v2_english.pdf", "lang": "en",
        "pipeline": [
            ("Zone 1 · Ingestion (Yahoo Finance)\n100 S&P 500 stocks + VOO + ^VIX · 2018–2026", TAN),
            ("Zone 2 · 16 stationary features\n+ dual targets at 7 sessions", TAN),
            ("Zone 3 · 80/20 split + embargo\nXGBoost Classifier + XGBoost Regressor", GREEN),
            ("Zone 4 · Top-5, −5% stop-loss, VIX ≤ 32\nInitial single-split experiment", "#F2E3A0"),
            ("Zone 5 · Walk-forward (24 quarterly windows)\nPath-dependent stop + baselines", "#F2B8A0"),
            ("Significance tests\nIC · bootstrap · alpha · Monte Carlo", "#F2B8A0"),
        ],
        "eq_series": {"dual_con": "Dual with Tech (path stop)", "dual_sin": "Dual without Tech (path stop)",
                      "piso": "Dual without Tech with floor (optimistic)"},
        "ylabel_cap": "Capital (USD)", "ylabel_seed": "Out-of-sample total return (%)",
        "ticks": ["Floor", "Path"], "unis": {"TODOS": "With Tech (100)", "SIN_TECH": "Without Tech (75)"},
        "seed_labels": ["Floor -5% (notebook)", "Path-dependent stop", "Published figure", "VOO (+27.6%)"],
    },
}


def fig_pipeline(cfg, figs):
    fig, ax = plt.subplots(figsize=(6.4, 7.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    h, gap, top = 1.4, 0.55, 11.7
    for i, (text, color) in enumerate(cfg["pipeline"]):
        y = top - i * (h + gap) - h
        box(ax, (0.4, y), 9.2, h, text, color, fs=10.5)
        if i < len(cfg["pipeline"]) - 1:
            arrow(ax, (5, y - 0.03), (5, y - gap + 0.03))
    fig.savefig(figs / "fig1_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_equity(cfg, figs):
    c = pd.read_csv(RES / "05_wf_curvas_capital.csv", parse_dates=["date"])
    s = cfg["eq_series"]
    series = [("TODOS", "Dual (liquidez VOO)", RED, "-", 2, s["dual_con"]),
              ("SIN_TECH", "Dual (liquidez VOO)", BLUE, "-", 2, s["dual_sin"]),
              ("SIN_TECH", "Dual con piso (Zona 4, optimista)", "#7FA7D6", ":", 1.5, s["piso"]),
              ("SIN_TECH", "VOO", "black", "--", 2, "VOO")]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for uni, nombre, color, ls, lw, label in series:
        d = c[(c["Universo"] == uni) & (c["Serie"] == nombre)]
        ax.plot(d["date"], d["capital"], color=color, ls=ls, lw=lw, label=label)
    ax.axhline(10000, color=GREY, lw=0.8)
    ax.set_ylabel(cfg["ylabel_cap"])
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(figs / "fig_equity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_seeds(cfg, figs):
    s = pd.read_csv(RES / "05_semillas.csv")
    lab_floor, lab_path, lab_pub, lab_voo = cfg["seed_labels"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True)
    rng = np.random.default_rng(0)
    for ax, uni in zip(axes, ["TODOS", "SIN_TECH"]):
        g = s[s["Universo"] == uni]
        for x, col, color, lab in [(0, "Retorno floor (%)", RED, lab_floor), (1, "Retorno path (%)", BLUE, lab_path)]:
            ax.scatter(x + rng.uniform(-.08, .08, len(g)), g[col], color=color, s=28, label=lab, zorder=3)
            ax.hlines(g[col].mean(), x - .22, x + .22, color=color, lw=2)
        ax.scatter([0], [REPORTADO[uni]], marker="*", s=160, color="gold", edgecolor="k", zorder=4, label=lab_pub)
        ax.axhline(VOO_CORTE_UNICO, color="k", ls="--", lw=1.2, label=lab_voo)
        ax.set_xticks([0, 1], cfg["ticks"])
        ax.set_xlim(-.5, 1.5)
        ax.set_title(cfg["unis"][uni])
        ax.grid(alpha=.25)
    axes[0].set_ylabel(cfg["ylabel_seed"])
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(figs / "fig_semillas.png", dpi=200)
    plt.close(fig)


def build_figures(cfg):
    figs = DOCS / cfg["figs"]
    figs.mkdir(exist_ok=True)
    fig_pipeline(cfg, figs)
    fig_equity(cfg, figs)
    fig_seeds(cfg, figs)


def build_pdf(cfg):
    figs = DOCS / cfg["figs"]
    body = markdown.markdown((DOCS / cfg["md"]).read_text(), extensions=["md_in_html", "tables"])
    css = (DOCS / "poster_v2.css").read_text()
    html = (f'<!doctype html><html lang="{cfg["lang"]}"><head><meta charset="utf-8"><style>{css}</style></head>'
            f'<body>{body}</body></html>')
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "poster.html"
        page.write_text(html.replace(f'src="{cfg["figs"]}/', f'src="{figs.as_uri()}/'))
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={ROOT / cfg['pdf']}", page.as_uri()], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["es", "en"], default="es")
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()
    config = IDIOMAS[args.lang]
    build_figures(config)
    if not args.figures_only:
        build_pdf(config)

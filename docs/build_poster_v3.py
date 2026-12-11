"""Genera el póster v3 (formato A0 vertical de posgrados USFQ) con los resultados de la Zona 5.

Las figuras y las tablas se leen de los CSV `05_*` que produce el notebook (output/04_Graficas_y_Tablas),
por lo que hay que ejecutar antes el notebook. Salida: poster_v3.pdf en la raíz del proyecto.

Dependencias: pip install -r docs/requirements.txt  (Google Chrome instalado).
Uso:          python docs/build_poster_v3.py [--figures-only]
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
RES = ROOT / "output" / "04_Graficas_y_Tablas"
FIGS = DOCS / "figures_v3"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

RED, DARK, BLUE, GREY = "#B41E1E", "#404040", "#1F4E9C", "#7A7A7A"
REPORTADO = {"TODOS": 37.81, "SIN_TECH": 77.41}  # cifras publicadas por la Celda 4B original (Colab)
VOO_CORTE_UNICO = 27.61
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.family": "DejaVu Sans"})


def fig_semillas():
    s = pd.read_csv(RES / "05_semillas.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.45), sharey=True)
    rng = np.random.default_rng(0)
    for ax, uni, titulo in zip(axes, ["TODOS", "SIN_TECH"], ["Con Tech (100)", "Sin Tech (75)"]):
        g = s[s["Universo"] == uni]
        for x, col, color, lab in [(0, "Retorno floor (%)", RED, "Piso -5 % (Zona 4)"),
                                   (1, "Retorno path (%)", BLUE, "Stop con trayectoria")]:
            ax.scatter(x + rng.uniform(-.08, .08, len(g)), g[col], color=color, s=48, label=lab, zorder=3)
            ax.hlines(g[col].mean(), x - .24, x + .24, color=color, lw=3)
        ax.scatter([0], [REPORTADO[uni]], marker="*", s=300, color="gold", edgecolor="k", zorder=4, label="Cifra publicada")
        ax.axhline(VOO_CORTE_UNICO, color="k", ls="--", lw=1.5, label="VOO (+27.6 %)")
        ax.set_xticks([0, 1], ["Piso", "Trayectoria"])
        ax.set_xlim(-.55, 1.55)
        ax.set_title(titulo, fontsize=15)
    axes[0].set_ylabel("Retorno total fuera de muestra (%)")
    axes[1].legend(frameon=False, fontsize=10.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_semillas.png", dpi=200)
    plt.close(fig)


def fig_equity():
    c = pd.read_csv(RES / "05_wf_curvas_capital.csv", parse_dates=["date"])
    series = [("TODOS", "Dual (liquidez VOO)", RED, "-", 2.6, "Dual con Tech (stop de trayectoria)"),
              ("SIN_TECH", "Dual (liquidez VOO)", BLUE, "-", 2.6, "Dual sin Tech (stop de trayectoria)"),
              ("SIN_TECH", "Dual con piso (Zona 4, optimista)", "#7FA7D6", ":", 2.2, "Dual sin Tech con piso (optimista)"),
              ("SIN_TECH", "VOO", "black", "--", 2.6, "VOO")]
    fig, ax = plt.subplots(figsize=(7.4, 4.45))
    for uni, nombre, color, ls, lw, label in series:
        d = c[(c["Universo"] == uni) & (c["Serie"] == nombre)]
        ax.plot(d["date"], d["capital"], color=color, ls=ls, lw=lw, label=label)
    ax.axhline(10000, color=GREY, lw=1)
    ax.set_ylabel("Capital (USD)")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_equity.png", dpi=200)
    plt.close(fig)


def fig_montecarlo():
    d = pd.read_csv(RES / "05_wf_montecarlo_dist.csv")
    mc = pd.read_csv(RES / "05_wf_montecarlo.csv")
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.45), sharex=True)
    for ax, uni, titulo in zip(axes, ["TODOS", "SIN_TECH"], ["Con Tech (100)", "Sin Tech (75)"]):
        fila = mc[(mc["Universo"] == uni) & (mc["Liquidez"] == "VOO") & (mc["Stop"] == "path") & (mc["Estrategia"] == "Dual")].iloc[0]
        ax.hist(d[d["Universo"] == uni]["retorno_aleatorio_pct"], bins=50, color="#C9C9C9")
        ax.axvline(fila["Retorno dual (%)"], color=RED, lw=3,
                   label=f"Dual: {fila['Retorno dual (%)']:+.1f} %  (p = {fila['p-valor retorno']:.2f})")
        ax.set_title(titulo, fontsize=14, loc="left")
        ax.legend(frameon=False, fontsize=11.5, loc="upper right")
        ax.set_yticks([])
    axes[1].set_xlabel("Retorno total (%) con selección aleatoria (mismo momento de entrada)")
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_montecarlo.png", dpi=200)
    plt.close(fig)


def build_figures():
    FIGS.mkdir(exist_ok=True)
    fig_semillas()
    fig_equity()
    fig_montecarlo()


def build_pdf():
    html = (DOCS / "poster_v3.html").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "poster.html"
        # file:// necesita rutas absolutas para las imágenes
        page.write_text(html.replace('src="figures_v3/', f'src="{FIGS.as_uri()}/')
                            .replace('src="assets/', f'src="{(DOCS / "assets").as_uri()}/'))
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={ROOT / 'poster_v3.pdf'}", page.as_uri()], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()
    build_figures()
    if not args.figures_only:
        build_pdf()

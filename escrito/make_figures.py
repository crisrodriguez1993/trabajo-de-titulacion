"""Genera las figuras estáticas del escrito a partir de los CSV que produce la Zona 5 del notebook.

Uso: python escrito/make_figures.py   (después de ejecutar el notebook)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "output" / "04_Graficas_y_Tablas"
OUT = ROOT / "escrito" / "figures"
OUT.mkdir(exist_ok=True)
UNIVERSOS = ["TODOS", "SIN_TECH"]
REPORTADO = {"TODOS": 37.81, "SIN_TECH": 77.41}  # cifras publicadas por la Celda 4B original (piso -5 %, semilla 42)
VOO_CORTE_UNICO = 27.61


def fig_equity():
    c = pd.read_csv(RES / "05_wf_curvas_capital.csv", parse_dates=["date"])
    estilos = {"Dual (liquidez VOO)": ("#1f77b4", "-", 2), "Dual (liquidez CASH)": ("#ff7f0e", ":", 2),
               "Dual con piso (Zona 4, optimista)": ("#C0392B", "-", 1), "Momentum Top-5": ("gray", "-", 1),
               "VOO": ("black", "--", 2)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, uni in zip(axes, UNIVERSOS):
        for nombre, (color, ls, lw) in estilos.items():
            d = c[(c["Universo"] == uni) & (c["Serie"] == nombre)]
            ax.plot(d["date"], d["capital"], color=color, ls=ls, lw=lw, label=nombre)
        ax.set_title(f"Walk-forward · {uni}")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Capital (USD)")
    fig.tight_layout()
    fig.savefig(OUT / "wf_equity.png", dpi=150)
    plt.close(fig)


def fig_montecarlo():
    d = pd.read_csv(RES / "05_wf_montecarlo_dist.csv")
    mc = pd.read_csv(RES / "05_wf_montecarlo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, uni in zip(axes, UNIVERSOS):
        real = mc[(mc["Universo"] == uni) & (mc["Liquidez"] == "VOO") & (mc["Stop"] == "path")]["Retorno dual (%)"].iloc[0]
        ax.hist(d[d["Universo"] == uni]["retorno_aleatorio_pct"], bins=50, color="#D6A35C")
        ax.axvline(real, color="#C0392B", lw=2, label=f"Dual: {real:.1f}%")
        ax.set_title(f"{uni} · stop de trayectoria · liquidez VOO")
        ax.set_xlabel("Retorno total (%) con selección aleatoria (mismo timing)")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "wf_montecarlo.png", dpi=150)
    plt.close(fig)


def fig_auc():
    m = pd.read_csv(RES / "05_wf_ml_por_fold.csv")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for uni, color in [("TODOS", "#C0392B"), ("SIN_TECH", "#2B6CB0")]:
        g = m[m["universo"] == uni]
        ax.plot(g["fold"], g["AUC"], "o-", color=color, label=uni)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_xlabel("Ventana trimestral fuera de muestra")
    ax.set_ylabel("ROC-AUC")
    ax.legend(frameon=False)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(OUT / "wf_auc_folds.png", dpi=150)
    plt.close(fig)


def fig_semillas():
    s = pd.read_csv(RES / "05_semillas.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True)
    rng = np.random.default_rng(0)
    for ax, uni in zip(axes, UNIVERSOS):
        g = s[s["Universo"] == uni]
        for x, col, color, lab in [(0, "Retorno floor (%)", "#C0392B", "Piso -5 % (notebook)"),
                                   (1, "Retorno path (%)", "#2B6CB0", "Stop con trayectoria")]:
            ax.scatter(x + rng.uniform(-.08, .08, len(g)), g[col], color=color, s=28, label=lab, zorder=3)
            ax.hlines(g[col].mean(), x - .22, x + .22, color=color, lw=2)
        ax.scatter([0], [REPORTADO[uni]], marker="*", s=160, color="gold", edgecolor="k", zorder=4, label="Cifra publicada")
        ax.axhline(VOO_CORTE_UNICO, color="k", ls="--", lw=1.2, label="VOO (+27.6 %)")
        ax.set_xticks([0, 1], ["Piso", "Trayectoria"])
        ax.set_xlim(-.5, 1.5)
        ax.set_title(uni)
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Retorno total fuera de muestra (%)")
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_semillas.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for f in [fig_equity, fig_montecarlo, fig_auc, fig_semillas]:
        f()
    print(sorted(p.name for p in OUT.iterdir()))

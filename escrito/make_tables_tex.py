"""Genera los fragmentos LaTeX de tablas del escrito a partir de los CSV que produce la Zona 5 del notebook.

Uso: python escrito/make_tables_tex.py   (después de ejecutar el notebook)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "output" / "04_Graficas_y_Tablas"
OUT = ROOT / "escrito" / "tablas"
OUT.mkdir(parents=True, exist_ok=True)
VOO_NOTEBOOK = 27.61


def n(x, d=1, sign=False):
    if pd.isna(x):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$")


def p(x):
    return "$<$0.01" if x < 0.0095 else f"{x:.2f}"


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def tab_semillas():
    s = pd.read_csv(RES / "05_semillas.csv")
    o = pd.read_csv(RES / "05_corte_unico_reproduccion.csv")
    rows = []
    nb = {"TODOS": 37.81, "SIN_TECH": 77.41}
    for uni, lab in [("TODOS", "Con Tech (100)"), ("SIN_TECH", "Sin Tech (75)")]:
        g = s[s["Universo"] == uni]
        r = o[o["Universo"] == uni].set_index("Stop")["Retorno total (%)"]
        cells = [lab, n(nb[uni], 1, True), n(r["floor"], 1, True), n(r["path"], 1, True)]
        for col in ["Retorno floor (%)", "Retorno path (%)"]:
            cells.append(f"{n(g[col].mean(), 1, True)} $\\pm$ {n(g[col].std(), 1)}")
            cells.append(f"[{n(g[col].min(), 1)}, {n(g[col].max(), 1)}]")
        cells.append(f"{(g['Retorno floor (%)'] > VOO_NOTEBOOK).sum()}/{(g['Retorno path (%)'] > VOO_NOTEBOOK).sum()}")
        rows.append(" & ".join(cells) + r" \\")
    write("tab_semillas.tex", [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Retorno total fuera de muestra (\%) del corte único 80/20 (feb.\ 2025--nov.\ 2026; VOO: +27.61\%). "
        r"``Piso'' es la regla del notebook; ``trayectoria'' es el stop-loss con cierres diarios. Las columnas de 10 semillas "
        r"muestran media $\pm$ desviación estándar y rango. La última columna cuenta semillas (de 10) que superan a VOO "
        r"con piso/trayectoria.}",
        r"\label{tab:semillas}",
        r"\begin{tabular}{lccccccccc}", r"\hline",
        r"Universo & Colab original & \multicolumn{2}{c}{Reproducción (semilla 42)} & \multicolumn{2}{c}{Piso, 10 semillas} & "
        r"\multicolumn{2}{c}{Trayectoria, 10 semillas} & Semillas$>$VOO \\",
        r" & (piso) & Piso & Trayectoria & Media $\pm$ DE & Rango & Media $\pm$ DE & Rango & (piso/tray.) \\ \hline",
        *[r.replace(r" \\", r" \\") for r in rows], r"\hline", r"\end{tabular}", r"\end{table*}"])


def tab_ml():
    ic = pd.read_csv(RES / "05_wf_ic_auc.csv").set_index("universo")
    ml = pd.read_csv(RES / "05_wf_ml_por_fold.csv")
    rows = []
    for uni, lab in [("TODOS", "Con Tech (100)"), ("SIN_TECH", "Sin Tech (75)")]:
        r, m = ic.loc[uni], ml[ml["universo"] == uni]
        rows.append(" & ".join([
            lab, n(m["tasa base (%)"].mean(), 1), f"{r['AUC medio folds']:.3f}",
            f"[{r['AUC min']:.3f}, {r['AUC max']:.3f}]", f"{int(r['Folds con AUC>0.5'])}/{int(r['Folds'])}",
            f"{r['IC medio (Spearman)']:.3f} ({r['t-stat IC']:.2f})", n(m['precision señal (%)'].mean(), 1)]) + r" \\")
    write("tab_ml.tex", [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{6pt}",
        r"\caption{Capacidad predictiva walk-forward (24 ventanas trimestrales, 2021--2026). IC: correlación de Spearman "
        r"entre alpha predicho y realizado en cada rebalanceo (estadístico $t$ entre paréntesis). La precisión es el promedio "
        r"por ventana de la señal dual.}",
        r"\label{tab:ml}",
        r"\begin{tabular}{lcccccc}", r"\hline",
        r"Universo & Tasa base (\%) & AUC medio & Rango AUC & Ventanas AUC$>$0.5 & IC ($t$) & Prec.\ señal (\%) \\ \hline",
        *rows, r"\hline", r"\end{tabular}", r"\end{table*}"])


def tab_wf():
    e = pd.read_csv(RES / "05_wf_estrategias.csv")
    e = e[(e["Stop"].isin(["path", "-"])) & (e["Liquidez"].isin(["VOO", "-"]))]
    rows = []
    for uni, lab in [("TODOS", "Con Tech (100)"), ("SIN_TECH", "Sin Tech (75)")]:
        rows.append(r"\multicolumn{8}{l}{\textit{Universo: " + lab + r"}} \\")
        for _, r in e[e["Universo"] == uni].iterrows():
            rows.append(" & ".join([r["Estrategia"].replace(" CON Tech (100)", "").replace(" SIN Tech (75)", ""),
                                    n(r["Retorno total (%)"], 1, True), n(r["CAGR (%)"], 1, True), n(r["Sharpe"], 2),
                                    n(r["Max DD (%)"], 1), n(r["Tiempo invertido (%)"], 1),
                                    f"{int(r['Operaciones']):,}".replace(",", "\\,"),
                                    n(r["Win rate ops (%)"], 1)]) + r" \\")
    v = e[e["Estrategia"].str.startswith("VOO")].iloc[0]
    rows.append(r"\hline")
    rows.append(" & ".join(["VOO (buy \\& hold)", n(v["Retorno total (%)"], 1, True), n(v["CAGR (%)"], 1, True),
                            n(v["Sharpe"], 2), n(v["Max DD (%)"], 1), "100", "--", "--"]) + r" \\")
    write("tab_wf.tex", [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{5pt}",
        r"\caption{Desempeño walk-forward (4 ene.\ 2021 -- 10 nov.\ 2026, 211 rebalanceos, \$10{,}000 iniciales) con stop-loss "
        r"de trayectoria diaria, comisión de 0.10\,\% por lado y liquidez estacionada en VOO. Sharpe con tasa libre de riesgo "
        r"de 4\,\% anual.}",
        r"\label{tab:wf}",
        r"\begin{tabular}{lccccccc}", r"\hline",
        r"Estrategia & Retorno (\%) & CAGR (\%) & Sharpe & Máx.\ DD (\%) & Invertido (\%) & Operaciones & Aciertos (\%) \\ \hline",
        *rows, r"\hline", r"\end{tabular}", r"\end{table*}"])


def tab_sig():
    s = pd.read_csv(RES / "05_wf_significancia.csv")
    mc = pd.read_csv(RES / "05_wf_montecarlo.csv")
    rows = []
    for stop, lab in [("path", "Trayectoria"), ("floor", "Piso")]:
        for uni, ul in [("TODOS", "Con Tech"), ("SIN_TECH", "Sin Tech")]:
            r = s[(s["Stop"] == stop) & (s["Liquidez"] == "VOO") & (s["Universo"] == uni) & (s["Estrategia"] == "Dual")].iloc[0]
            m = mc[(mc["Stop"] == stop) & (mc["Liquidez"] == "VOO") & (mc["Universo"] == uni) & (mc["Estrategia"] == "Dual")].iloc[0]
            rows.append(" & ".join([
                f"{lab} / {ul}", n(r["Activo anualizado (%)"], 1, True), r["IC95 bootstrap activo anual (%)"].replace("-", "$-$"),
                p(r["p-valor (2 colas)"]), n(r["Alpha anual vs VOO (%)"], 1, True), n(r["t-stat alpha"], 2),
                n(r["Beta"], 2), n(m["Retorno aleatorio mediana (%)"], 1), p(m["p-valor retorno"]),
                p(m["p-valor Sharpe"])]) + r" \\")
        if stop == "path":
            rows.append(r"\hline")
    write("tab_sig.tex", [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Pruebas de significancia de la estrategia dual frente a VOO (liquidez en VOO). Retorno activo anualizado con "
        r"IC al 95\,\% por bootstrap por bloques (bloque de 4 periodos, 5{,}000 réplicas) y prueba $t$; alpha y beta de la "
        r"regresión del exceso de retorno sobre el de VOO; Monte Carlo: 2{,}000 portafolios con selección aleatoria, igual "
        r"momento de entrada y número de posiciones. Las filas ``Piso'' reproducen la regla optimista del notebook.}",
        r"\label{tab:sig}",
        r"\begin{tabular}{lccccccccc}", r"\hline",
        r"Stop / universo & Activo anual (\%) & IC 95\,\% & $p$ (activo) & Alpha (\%) & $t_\alpha$ & Beta & "
        r"Aleat.\ mediana (\%) & $p$ ret. & $p$ Sharpe \\ \hline",
        *rows, r"\hline", r"\end{tabular}", r"\end{table*}"])


def tab_umbral():
    t = pd.read_csv(RES / "05_wf_sensibilidad_umbral.csv")
    rows = []
    for thr in sorted(t["Umbral"].unique()):
        a, b = (t[(t["Umbral"] == thr) & (t["Universo"] == u)].iloc[0] for u in ["TODOS", "SIN_TECH"])
        rows.append(" & ".join([f"{thr:.2f}", n(a["Retorno total (%)"], 1, True), n(a["Sharpe"], 2),
                                n(a["Tiempo invertido (%)"], 0), n(b["Retorno total (%)"], 1, True), n(b["Sharpe"], 2),
                                n(b["Tiempo invertido (%)"], 0)]) + r" \\")
    write("tab_umbral.tex", [
        r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Sensibilidad al umbral de probabilidad (walk-forward, stop de trayectoria, liquidez en VOO; VOO: +110.3\,\%).}",
        r"\label{tab:umbral}",
        r"\begin{tabular}{ccccccc}", r"\hline",
        r" & \multicolumn{3}{c}{Con Tech} & \multicolumn{3}{c}{Sin Tech} \\",
        r"Umbral & Ret.\ (\%) & Sharpe & Inv.\ (\%) & Ret.\ (\%) & Sharpe & Inv.\ (\%) \\ \hline",
        *rows, r"\hline", r"\end{tabular}", r"\end{table}"])


def tab_anual():
    a = pd.read_csv(RES / "05_wf_anual.csv")
    rows = [" & ".join([str(int(r["date"])), n(r["Dual TODOS"], 1, True), n(r["Dual SIN_TECH"], 1, True),
                        n(r["Regressor solo SIN_TECH"], 1, True), n(r["VOO"], 1, True)]) + r" \\" for _, r in a.iterrows()]
    write("tab_anual.tex", [
        r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Retorno anual (\%) de la estrategia dual, del regresor solo sin tecnología y de VOO (stop de trayectoria, liquidez en VOO). 2026 llega hasta nov.}",
        r"\label{tab:anual}",
        r"\begin{tabular}{ccccc}", r"\hline", r"Año & Dual con Tech & Dual sin Tech & Regresor sin Tech & VOO \\ \hline",
        *rows, r"\hline", r"\end{tabular}", r"\end{table}"])


def tab_csrank():
    c = pd.read_csv(RES / "05_wf_csrank.csv")
    rows = []
    for uni, lab in [("TODOS", "Con Tech (100)"), ("SIN_TECH", "Sin Tech (75)")]:
        r = c[c["Universo"] == uni].iloc[0]
        rows.append(" & ".join([lab, n(r["Retorno total (%)"], 1, True), n(r["Sharpe"], 2), n(r["Max DD (%)"], 1),
                                f"{r['IC medio (Spearman)']:.3f}", p(r["p-valor Monte Carlo"])]) + r" \\")
    v = c[c["Universo"] == "-"].iloc[0]
    rows.append(r"\hline")
    rows.append(" & ".join(["VOO", n(v["Retorno total (%)"], 1, True), n(v["Sharpe"], 2), n(v["Max DD (%)"], 1), "--", "--"]) + r" \\")
    write("tab_csrank.tex", [
        r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Variante exploratoria con variables en rango percentil por día (walk-forward, stop de trayectoria, liquidez en VOO). DD: máxima caída; $p$ MC: Monte Carlo.}",
        r"\label{tab:csrank}",
        r"\begin{tabular}{lccccc}", r"\hline",
        r"Universo & Ret.\ (\%) & Sharpe & DD (\%) & IC & $p$ MC \\ \hline",
        *rows, r"\hline", r"\end{tabular}", r"\end{table}"])


if __name__ == "__main__":
    for f in [tab_semillas, tab_ml, tab_wf, tab_sig, tab_umbral, tab_anual, tab_csrank]:
        f()
    print(sorted(p.name for p in OUT.iterdir()))

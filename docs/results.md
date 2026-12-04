<div class="header" markdown="1">

# SELECCIÓN CUANTITATIVA DE PORTAFOLIOS DEL S&P 500 MEDIANTE UNA ARQUITECTURA DUAL XGBOOST PARA GENERAR ALPHA SOBRE EL BENCHMARK VOO

<p class="authors">Cristian Rodríguez</p>
<p class="affil">Maestría en Inteligencia Artificial Aplicada · Trabajo de Titulación</p>

</div>

<div class="columns" markdown="1">

<div class="col col-left" markdown="1">

## 1. INTRODUCCIÓN

Los inversionistas pasivos replican el índice S&P 500 (ETF **VOO**). Superarlo de forma sostenida —generar *Alpha*— es difícil, y más cuando el índice está concentrado en pocas empresas tecnológicas tras el auge de la IA generativa.

Este trabajo construye un motor de *machine learning* supervisado que, cada semana, **selecciona acciones del S&P 500 con mayor probabilidad de superar a VOO** y evalúa el portafolio resultante **fuera de muestra**.

Contribuciones: (i) arquitectura **dual** XGBoost (clasificador + regresor) con consenso de ambos modelos; (ii) 16 variables **estacionarias**, incluido el índice de volatilidad **^VIX**; (iii) partición cronológica con **embargo anti-leakage**; (iv) experimento comparativo **con y sin** acciones Technology/Communication.

<img src="figures/fig1_pipeline.png" class="fig-pipeline">

**Fig. 1.** Pipeline en cuatro zonas del notebook en cascada.

<div class="logos">Datos: Yahoo Finance (<code>yfinance</code>) · Código: <code>notebooks/quantitative-alpha-sp500-xgboost.ipynb</code></div>

## 5. REFERENCIAS

<div class="refs" markdown="1">

[1] T. Chen y C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” *KDD*, 2016.

[2] S. Gu, B. Kelly y D. Xiu, “Empirical Asset Pricing via Machine Learning,” *Rev. Financial Studies*, 33(5), 2020.

[3] M. López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018.

[4] N. Jegadeesh y S. Titman, “Returns to Buying Winners and Selling Losers,” *J. Finance*, 1993.

[5] W. F. Sharpe, “The Sharpe Ratio,” *J. Portfolio Management*, 1994.

[6] R. E. Whaley, “The Investor Fear Gauge,” *J. Portfolio Management*, 2000.

</div>

</div>

<div class="col col-mid" markdown="1">

## 2. METODOLOGÍA

### 2.1 Datos y variables estacionarias

- **Universo:** 100 acciones de los 11 sectores GICS (25 Tech/Communication + 75 tradicionales), VOO como benchmark y ^VIX como factor exógeno; 2018‑01‑02 a 2026‑11‑26 (228,279 registros).
- **16 variables sin escala:** 4 retornos log rezagados, EMA 10/50, distancia a SMA‑20, pendiente 5d, RSI‑14, MACD (línea, señal, histograma), %B de Bollinger, NATR‑14, cambio log de volumen, y 2 del VIX (`ret_log_vix`, `vix_dist_sma20`).
- **Targets (7 sesiones):** `target_alpha_cont` = exceso de retorno log vs VOO y `target_bin` = 1 si supera a VOO. Matriz final: **221,900** observaciones; solo **49.69 %** de los días tienen alpha positivo.

<img src="figures/fig2_sectores.png" class="fig-wide">

**Fig. 2.** Evolución por sector (base 100). Technology: **8.1×** vs VOO: **3.1×**.

### 2.2 Dual XGBoost con control anti-leakage

<img src="figures/fig3_split.png" class="fig-wide">

**Fig. 3.** Split cronológico 80/20 con embargo igual al horizonte (7 sesiones).

- **Classifier** → P(alpha > 0); **Regressor** → alpha esperado. Ambos: 300 árboles, profundidad 4, *learning rate* 0.03, *subsample* y *colsample* 0.8, L1 = 1, L2 = 2.
- **Señal de compra dual:** Prob ≥ **0.58** *y* Alpha predicho > 0.

### 2.3 Simulación del portafolio

- Capital inicial **$10,000**; rebalanceo no solapado cada 7 sesiones; **Top‑5** por score = Prob × Alpha predicho, igual ponderación.
- *Stop‑loss* −5 %, comisión 0.10 % por lado, sin nuevas posiciones si **VIX > 32**.
- Sin señales: capital en efectivo (4A) o **estacionado en VOO** (experimento final 4B).

</div>

<div class="col col-right" markdown="1">

## 3. RESULTADOS (FUERA DE MUESTRA)

### 3.1 Capacidad predictiva (Test: 2025‑02‑12 a 2026‑11‑16)

| Modelo / filtro | Precision | Accuracy | ROC‑AUC | Señales | Alpha prom./op |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classifier (Prob ≥ 0.58) | 53.69 % | 51.33 % | 0.5067 | 583 | +0.712 % |
| **Filtro dual** | **54.45 %** | 51.35 % | 0.5067 | 573 | **+0.878 %** |

La precisión supera la tasa base (49.69 %), pero el ROC‑AUC ≈ 0.51 indica un poder de ordenamiento **débil**. Las importancias son planas (4–11 %): NATR‑14, `vix_dist_sma20`, EMA 10/50 y pendiente 5d lideran.

<img src="figures/fig4_importancia.png" class="fig-imp">

**Fig. 4.** Importancia de variables, modelo TODOS (7d).

### 3.2 Experimento final: portafolio vs VOO ($10,000 iniciales)

| Estrategia | Capital final | Retorno | CAGR | Sharpe | Max DD | Tiempo invertido |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dual CON Tech (100) | $13,780.59 | +37.81 % | +20.12 % | 0.76 | −12.38 % | 54.0 % |
| **Dual SIN Tech (75)** | **$17,740.79** | **+77.41 %** | **+38.78 %** | **1.97** | **−5.75 %** | 36.5 % |
| VOO (pasivo) | $12,760.96 | +27.61 % | +14.95 % | 0.82 | −10.62 % | 100 % |

<img src="figures/fig5_equity.png" class="fig-wide">

**Fig. 5.** Curvas de capital fuera de muestra (liquidez estacionada en VOO).

## 4. CONCLUSIONES

- Ambos portafolios duales **superaron a VOO** en retorno (+10.2 pp CON Tech; **+49.8 pp** SIN Tech); el universo tradicional además mejoró el Sharpe (1.97 vs 0.82) y el drawdown (−5.75 % vs −10.62 %).
- Con efectivo ocioso al 0 % (4A, universo TODOS) el portafolio rindió **+22.16 %** y **no** superó a VOO (+27.61 %): parte del alpha proviene de **estacionar liquidez en VOO**.
- El modelo SIN Tech tuvo precision de 45.19 % y win rate de 48.08 %, y permaneció 63.5 % del tiempo en VOO: su resultado no se explica por una alta tasa de acierto. Es una asociación empírica, no causal.
- **Limitaciones:** un único periodo de prueba (~21 meses), ROC‑AUC ≈ 0.51, stop‑loss aplicado como piso sobre el retorno del periodo, sin slippage ni impuestos. Se requiere validación *walk‑forward*.

</div>

</div>

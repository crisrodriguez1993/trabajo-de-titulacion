<div class="header" markdown="1">

# ¿PUEDE UN MODELO XGBOOST DUAL GENERAR ALPHA SOBRE EL S&P 500? EVALUACIÓN WALK-FORWARD FRENTE AL BENCHMARK VOO

<p class="authors">Cristian Rodríguez</p>
<p class="affil">Maestría en Inteligencia Artificial · Universidad San Francisco de Quito USFQ · Director: Alejandro Proaño</p>

</div>

<div class="columns" markdown="1">

<div class="col col-left" markdown="1">

## 1. INTRODUCCIÓN

Superar de forma sostenida al S&P 500 (ETF **VOO**) es difícil, y los resultados de un backtest pueden ser engañosos si no se evalúan con rigor.

Un modelo **dual XGBoost** (clasificador de P(alpha > 0) y regresor de alpha) con 16 variables estacionarias y el VIX parecía **superar a VOO** en un experimento de corte único. Este trabajo **audita esa conclusión**:

- ¿Resiste a la regla de stop-loss, a la semilla y a los datos?
- ¿Se mantiene con **walk-forward** y baselines?
- ¿Es el alpha **distinguible del azar**?

<img src="figures_v2/fig1_pipeline.png" class="fig-pipeline">

**Fig. 1.** Pipeline del cuaderno: cinco zonas, la última de validación.

## 5. REFERENCIAS

<div class="refs" markdown="1">

[1] T. Chen y C. Guestrin, “XGBoost: A scalable tree boosting system,” *KDD*, 2016.

[2] S. Gu, B. Kelly y D. Xiu, “Empirical asset pricing via machine learning,” *Rev. Financial Studies*, 2020.

[3] M. López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018.

[4] D. Bailey et al., “Pseudo-mathematics and financial charlatanism,” *Notices AMS*, 2014.

[5] C. Harvey, Y. Liu y H. Zhu, “…and the cross-section of expected returns,” *Rev. Financial Studies*, 2016.

[6] R. Whaley, “The investor fear gauge,” *J. Portfolio Management*, 2000.

</div>

</div>

<div class="col col-mid" markdown="1">

## 2. METODOLOGÍA

- **Datos:** 100 acciones del S&P 500 (25 Tech/Comunicación + 75 resto), VOO y ^VIX; 2018–2026; 221,900 observaciones.
- **Modelo dual:** el clasificador y el regresor (300 árboles, profundidad 4) deben coincidir: Prob ≥ 0.58 **y** alpha predicho > 0. Top‑5 por Prob × alpha, rebalanceo cada 7 sesiones, comisión 0.10 %, VIX ≤ 32.
- **Corte único (Zona 4):** 80/20 con embargo; ~21 meses de prueba.
- **Walk-forward (Zona 5):** ventana expansiva con embargo, reentrenada cada trimestre: **24 ventanas, 211 rebalanceos** (2021–2026).
- **Stop-loss −5 %:** *piso* (Zona 4) = `max(ret, −5 %)` sobre el retorno final; *trayectoria* = sale en el primer cierre diario con pérdida ≥ 5 %.
- **Pruebas:** IC de Spearman, bootstrap por bloques, regresión de alpha vs VOO y **Monte Carlo** (selección aleatoria con el mismo momento de entrada).

## 3. RESULTADOS

### 3.1 El experimento inicial no es robusto

| Corte único 2025–2026 | Colab original | Re-ejecución local | VOO |
| :--- | :---: | :---: | :---: |
| Dual con Tech | +37.8 % | +49.4 % | +27.6 % |
| Dual sin Tech | **+77.4 %** | **+21.4 %** | +27.6 % |

El mismo código dio +77.4 % y +21.4 % al cambiar los datos descargados. Con 10 semillas, el retorno sin Tech varía de +16.7 % a +75.1 % (piso) y de −2.1 % a +49.3 % (trayectoria).

<img src="figures_v2/fig_semillas.png" class="fig-wide">

**Fig. 2.** Retorno del corte único según la semilla y la regla de stop-loss.

El **piso** equivale a una opción *put* gratuita que VOO no tiene: el portafolio igualmente ponderado, sin habilidad alguna, rinde +225 % con el piso y +35 % con stop realista.

</div>

<div class="col col-right" markdown="1">

### 3.2 Capacidad predictiva (walk-forward, 24 ventanas)

**ROC-AUC = 0.502 (con Tech) y 0.504 (sin Tech)**; entre 9 y 12 de 24 ventanas están por debajo del azar. **IC = 0.016 (t = 1.23) y 0.025 (t = 1.85)**: el modelo casi no ordena las acciones mejor que el azar.

### 3.3 Portafolio con stop realista (2021–2026, $10,000)

| Estrategia | Retorno | Sharpe | Máx. DD |
| :--- | :---: | :---: | :---: |
| Dual con Tech (100) | +44.0 % | 0.24 | −58.4 % |
| Dual sin Tech (75) | +109.9 % | 0.50 | −24.2 % |
| Regresor solo, sin Tech* | +256.5 % | 0.93 | −18.9 % |
| Equal-weight sin Tech | +38.0 % | 0.18 | −15.4 % |
| **VOO (buy & hold)** | **+110.3 %** | **0.64** | **−22.5 %** |

<img src="figures_v2/fig_equity.png" class="fig-wide">

**Fig. 3.** Curvas de capital walk-forward. La línea punteada es la misma estrategia con el piso de la Zona 4: +449 %.

### 3.4 ¿Es el alpha distinguible del azar?

| Estrategia vs VOO | Activo anual | p (activo) | Alpha (t) | Monte Carlo p |
| :--- | :---: | :---: | :---: | :---: |
| Dual con Tech | −1.7 % | 0.89 | −4.7 % (−0.40) | 0.40 |
| Dual sin Tech | +1.2 % | 0.85 | +1.2 % (0.18) | 0.18 |
| Regresor sin Tech* | +10.1 % | 0.14 | +11.1 % (1.62) | **< 0.001** |

\* Hallazgo exploratorio, identificado después de ver varias variantes; los *p* no están corregidos por múltiples pruebas.

## 4. CONCLUSIONES

- La ventaja inicial **no se sostiene**: depende del piso del stop-loss, de la semilla y de la descarga de datos.
- La estrategia dual **no supera a VOO** (+44.0 % y +109.9 % vs +110.3 %); su alpha **no difiere de cero** (p = 0.89 y 0.85) y su selección **no supera a una aleatoria**.
- El **regresor solo sin Tech** supera a la selección aleatoria (p < 0.001), pero su ventaja sobre VOO **no es significativa** (p = 0.14): requiere confirmación fuera de muestra.
- **Limitaciones:** universo con sesgo de supervivencia, un solo periodo histórico, sin slippage ni impuestos.
- **Contribución:** un protocolo reproducible que cuantifica los sesgos de un backtest.

</div>

</div>

# Quantitative Portfolio Selection System vs. S&P 500 via Dual XGBoost Architecture

| | |
| :--- | :--- |
| **Author** | Cristian Rodríguez |
| **Student code** | 00341440 |
| **Advisor** | Alejandro Proaño |
| **Program** | Maestría en Inteligencia Artificial, Universidad San Francisco de Quito (USFQ) |
| **Version** | `v1.0.1` (final delivery) |

Thesis project focused on the design, out-of-sample validation, and financial backtesting of a supervised machine learning engine for selecting *S&P 500* equities capable of generating excess returns (*Alpha*) over the passive *VOO* benchmark. The system integrates macroeconomic volatility regime filters (*^VIX*) and empirically evaluates the structural impact of the technology sector following the Artificial Intelligence market surge.

### Company Universe Downloaded by the Notebook

The notebook downloads 100 S&P 500 companies. Their ticker symbols and the sector assigned by the notebook are listed below, along with each company's common business name. It also downloads *VOO* as the benchmark and *^VIX* as the volatility index; neither is part of the 100-company universe.

| Sector (as assigned by the notebook) | Company tickers and common business names |
| :--- | :--- |
| Technology | NVDA — NVIDIA; MSFT — Microsoft; AAPL — Apple; AVGO — Broadcom; ORCL — Oracle; CRM — Salesforce; AMD — Advanced Micro Devices; ADBE — Adobe; CSCO — Cisco; ACN — Accenture; IBM — IBM; INTU — Intuit; QCOM — Qualcomm; TXN — Texas Instruments; AMAT — Applied Materials; NOW — ServiceNow; ADI — Analog Devices; MU — Micron Technology |
| Communication | GOOGL — Alphabet (Class A); META — Meta Platforms; NFLX — Netflix; DIS — The Walt Disney Company; TMUS — T-Mobile US; VZ — Verizon; CMCSA — Comcast |
| Financials | JPM — JPMorgan Chase; BAC — Bank of America; WFC — Wells Fargo; GS — Goldman Sachs; MS — Morgan Stanley; BLK — BlackRock; C — Citigroup; V — Visa; MA — Mastercard; AXP — American Express; SPGI — S&P Global; CB — Chubb; PGR — Progressive |
| Healthcare | LLY — Eli Lilly; UNH — UnitedHealth Group; JNJ — Johnson & Johnson; ABBV — AbbVie; MRK — Merck; TMO — Thermo Fisher Scientific; ABT — Abbott Laboratories; DHR — Danaher; PFE — Pfizer; AMGN — Amgen; ISRG — Intuitive Surgical; SYK — Stryker; GILD — Gilead Sciences |
| Industrials | DE — Deere & Company (John Deere); UNP — Union Pacific; CAT — Caterpillar; HON — Honeywell; GE — GE Aerospace; UPS — UPS (United Parcel Service); RTX — RTX; BA — Boeing; LMT — Lockheed Martin; ETN — Eaton; ADP — ADP (Automatic Data Processing); MMM — 3M; ITW — Illinois Tool Works |
| Consumer Defensive | PG — Procter & Gamble; KO — Coca-Cola; PEP — PepsiCo; COST — Costco Wholesale; WMT — Walmart; PM — Philip Morris International; MDLZ — Mondelēz International; CL — Colgate-Palmolive; MO — Altria Group; TGT — Target; KMB — Kimberly-Clark; GIS — General Mills |
| Consumer Cyclical | AMZN — Amazon; TSLA — Tesla; HD — The Home Depot; MCD — McDonald's; NKE — Nike; LOW — Lowe's; SBUX — Starbucks; TJX — TJX Companies; BKNG — Booking Holdings; MAR — Marriott International; F — Ford Motor Company; GM — General Motors |
| Energy, Materials, and Utilities | XOM — Exxon Mobil; CVX — Chevron; COP — ConocoPhillips; SLB — SLB (formerly Schlumberger); EOG — EOG Resources; LIN — Linde; APD — Air Products; SHW — Sherwin-Williams; FCX — Freeport-McMoRan; NEE — NextEra Energy; DUK — Duke Energy; SO — Southern Company |

---

## Pipeline Architecture (5 Zones)

```mermaid
flowchart TD
    subgraph Z1 [Zone 1: Ingestion & Financial Diagnostics]
        A1[Yahoo Finance API<br/>2018 - 2026] --> A2[100 S&P 500 Stocks<br/>+ VOO Benchmark + ^VIX]
        A2 --> A3[Nominal Exploration, Simulator<br/>& Base-100 Sector Analysis]
    end

    subgraph Z2 [Zone 2: Stationary Feature Engineering]
        A2 --> B1[14 Scale-Free<br/>Technical Indicators]
        A2 --> B2[2 Exogenous ^VIX Factors<br/>ret_log_vix & vix_dist_sma20]
        B1 & B2 --> B3[Consolidated Matrix ~221,900 obs.<br/>+ Dual Targets 7d & 21d]
    end

    subgraph Z3 [Zone 3: Anti-Leakage Dual XGBoost Training]
        B3 --> C1[Chronological 80/20 Split<br/>+ 7-Day Temporal Embargo]
        C1 --> C2[XGBoost Classifier<br/>Probability Alpha > 0]
        C1 --> C3[XGBoost Regressor<br/>Expected Alpha Magnitude]
        C2 & C3 --> C4[Dual Conviction Filter<br/>Prob >= 0.58 & Alpha_pred > 0]
    end

    subgraph Z4 [Zone 4: Portfolio Backtesting & Final Experiment]
        C4 --> D1[Cross-Sectional Top-K Ranking<br/>Score = Prob × Alpha_pred]
      D1 --> D2[Risk Management<br/>-5% Stop-Loss, VIX <= 32, Commissions]
        D2 --> D3[Out-of-Sample Comparison<br/>With Tech vs. Non-Tech vs. VOO]
    end

    subgraph Z5 [Zone 5: Walk-Forward Robustness Validation]
        D3 --> E1[24 Quarterly Walk-Forward Windows<br/>Expanding Train + Embargo]
        E1 --> E2[Path-Dependent Stop-Loss<br/>+ Baselines]
        E2 --> E3[Significance Tests<br/>IC, Bootstrap, Alpha, Monte Carlo]
    end

```

---

## Methodological Breakdown by Zone

1. *Zone 1 — Data Ingestion & Financial Diagnostics (1A – 1D):*
   * Automated download with local caching (.parquet) of daily adjusted series (2018–2026) for 100 representative equities grouped into eight sector groups by the notebook (Technology, Communication, Financials, Healthcare, Industrials, Consumer Defensive, Consumer Cyclical, and Energy/Materials/Utilities), the *VOO* ETF, and the *^VIX* volatility index.
   * Exploratory analysis of nominal prices, single-stock capital simulator against VOO, and Base-100 normalized sector comparison to diagnose post-AI market concentration.

2. *Zone 2 — Stationary Feature Engineering & Dual Targets (2A – 2C):*
   * Transformation of raw price series into *16 stationary, scale-free predictive features* (multi-horizon log returns, exponential moving average ratios, RSI-14, normalized MACD, Bollinger Bands %B, normalized volatility NATR-14, log volume change, and ^VIX deviation from its 20-day moving average).
   * Definition of dual supervised targets over tactical (7 trading days) and monthly (21 trading days) horizons:
     * target_alpha_cont: Continuous excess log return relative to VOO.
     * target_bin: Binary label (1 if the stock outperforms VOO, 0 otherwise).

3. *Zone 3 — Dual XGBoost Training with Anti-Leakage Control (3A – 3C):*
   * *Strict Chronological Split (80% Train / 20% Test)* incorporating a *temporal embargo* equal to the prediction horizon to prevent forward-return overlap between training and test sets.
   * *Dual Architecture:* Combines an XGBClassifier (optimized for Precision) with an XGBRegressor (continuous Alpha magnitude forecasting), requiring consensus between both models before triggering a buy signal.
   * Model explainability (Feature Importance) and granular per-ticker signal auditing.

4. *Zone 4 — Portfolio Backtesting & Comparative Experiment (4A – 4B):*
   * Real-capital simulation ($10,000 USD initial capital) over the Out-of-Sample period (2025–2026), periodically selecting the *Top-5 equities* ranked by conviction score ($\text{Probability} \times \text{Expected Alpha}$).
   * Enforces per-trade maximum loss limits (Stop-Loss = -5.0%), macro panic regime filtering (VIX <= 32), transaction costs (0.10% per side), and efficient idle-cash allocation.
   * Empirically contrasts the performance of the *Full Universe (100 stocks)* against the *Traditional Non-Tech Universe (75 stocks)* and the *VOO* benchmark.

5. *Zone 5 — Walk-Forward Robustness Validation (5A – 5E):*
   * Expanding-window walk-forward retraining (24 quarterly out-of-sample windows, 211 non-overlapping rebalances, Jan 2021 – Nov 2026) with the same anti-leakage embargo.
   * A path-dependent stop-loss (exit at the first daily close with a loss of at least 5%) compared with the Zone 4 end-of-period floor, plus baselines (classifier-only, regressor-only, momentum, equal-weight, `VOO`).
   * Significance tests: information coefficient, block bootstrap of the active return, alpha regression, and a Monte Carlo test against random stock selection with the same timing.
   * Sensitivity to the probability threshold, the calendar year, a percentile-rank feature variant, and the XGBoost random seed.

---

## Key Experimental Results

### Initial experiment: single split (Zone 4, Feb 2025 – Nov 2026)

> **These figures are not robust.** The same code produced very different results on two executions (different data download and environment), and they depend on the stop-loss implementation and on the XGBoost seed. Zone 5 explains why.

| Strategy / Universe | Original run (Colab): Return / Sharpe | Local re-run: Return / Sharpe |
| :--- | :---: | :---: |
| Dual Model WITH TECH (100 stocks) | +37.81% / 0.76 | +49.37% / 0.94 |
| Dual Model NON-TECH (75 stocks) | +77.41% / 1.97 | +21.39% / 0.54 |
| Passive VOO benchmark | +27.61% / 0.82 | +27.61% / 0.82 |

### Walk-forward validation (Zone 5, Jan 2021 – Nov 2026, 211 rebalances)

`VOO` returned **+110.3%** (Sharpe 0.64) over the same period. Stop-loss with daily price path, idle capital parked in `VOO`:

| Finding | Result |
| :--- | :--- |
| Predictive power | ROC-AUC ≈ 0.50 and information coefficient ≈ 0.02 |
| Dual strategy return | +44.0% (with Tech) and +109.9% (without Tech) vs. +110.3% for `VOO` |
| Annual alpha vs. `VOO` | Not distinguishable from zero (p = 0.89 and p = 0.85) |
| Dual selection vs. random (Monte Carlo) | p = 0.40 and p = 0.18 — no evidence of selection skill |
| Effect of the Zone 4 stop-loss floor | The same strategies show +460% and +449%; the floor behaves like a free put option |
| Single-split sensitivity to the seed | With Tech: -41.7% to +11.7% (path stop); no-Tech: -2.1% to +49.3% (10 seeds) |
| Exploratory finding | Regressor-only on the no-Tech universe: +256.5%, Monte Carlo p < 0.001, but its active return vs. `VOO` is not significant (p = 0.14) and needs out-of-sample confirmation |

---

## Thesis Poster

The results poster is available at [`poster.pdf`](poster.pdf) (A0, USFQ Posgrados format). It summarizes the walk-forward validation of Zone 5.

---

## Execution Instructions

The whole study, including the walk-forward validation, is in `notebooks/quantitative-alpha-sp500-xgboost.ipynb`. *Cell 1A* detects the environment: in Google Colab it stores everything in Google Drive, and anywhere else it uses an `output/` folder at the project root (created automatically).

> **Tested with** Python 3.15, from a fresh clone and a fresh virtual environment, with the packages in `requirements.txt` plus `jupyter`. Other Python versions were not tested.

### Option A: Run on Google Colab
1. Open `notebooks/quantitative-alpha-sp500-xgboost.ipynb` in [Google Colab](https://colab.research.google.com/).
2. **Adjust the storage path in *Cell 1A*.** The variable `RUTA_BASE` points to the author's Google Drive folder (`/content/drive/MyDrive/12. Software Projects/...`). Change it to a folder in *your* Drive, for example `/content/drive/MyDrive/trabajo-de-titulacion`. The notebook creates the subfolders (raw data, processed data, models, charts and tables) by itself.
3. Run all cells sequentially from *Zone 1* through *Zone 5* (Runtime -> Run all) and authorize Google Drive access when *Cell 1A* asks for it.

### Option B: Local Execution
1. Clone this repository:
   ```bash
   git clone https://github.com/crisrodriguez1993/trabajo-de-titulacion.git
   cd trabajo-de-titulacion
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt jupyter
   ```

3. Open the notebook in VS Code or Jupyter and run the cells in order, or run it headless:
   ```bash
   jupyter nbconvert --to notebook --execute --output executed.ipynb notebooks/quantitative-alpha-sp500-xgboost.ipynb
   ```
   No path needs to be changed: data, models, charts and tables are written to `output/`.

A full run takes about **6 minutes** (measured on a 10-core Mac from a fresh clone, including the Yahoo Finance download, model training and the Zone 5 simulations); slower machines or Colab may take longer. The notebook already contains the stored outputs of the author's run, so you can read the results without executing anything.

### How to know the run went well
The Zone 5 tables are saved as CSV files with the prefix `05_` in `output/04_Graficas_y_Tablas/`. Some quantities are stable across runs and some are not (see the next section):

| Quantity | Expected | Stable across downloads? |
| :--- | :--- | :---: |
| `VOO` buy-and-hold over the walk-forward period | about +110% | Yes |
| Walk-forward ROC-AUC | about 0.50 | Yes |
| Information coefficient | about 0.02 | Yes |
| Dual strategy vs. `VOO` | no clear outperformance | Qualitatively |
| Absolute return of each strategy | varies widely | No |

### Data vintage: results depend on the download date
The price dataset is not stored in this repository, and Yahoo Finance recomputes its *adjusted* prices retroactively whenever a stock pays a dividend. Two downloads made days apart can therefore differ. In a check made five days after the author's download, 5 of the 102 tickers (ADP, BKNG, BLK, CB, WMT) differed by 0.2%-0.6% in their adjusted closing prices, with identical volumes and dates. That was enough to change strategy returns by tens of percentage points: for example, the dual strategy with Tech went from +44.0% to +30.9%, and the regressor-only strategy without Tech from +256.5% to +181.7%. XGBoost itself is deterministic (identical predictions across separate processes with the same data), so these differences come from the data. This sensitivity is itself one of the findings of the study. Without the author's dataset, do not expect to reproduce the absolute returns exactly; the qualitative conclusions are what should hold. To reproduce the exact figures, use the dataset below.

### Reproducing the author's exact figures
The adjusted-price file used for the reported results (Zone 5, 100 stocks + `VOO` + `^VIX`, 2018-01-02 to 2026-11-26) is shared outside the repository:

* Download: [precios_100_2018-01-01_a_2026-11-27.parquet](https://drive.google.com/file/d/17_kIyGkjYImyAuYZXIYGL0dK4LHuOxRM/view?usp=sharing) (9 MB)
* SHA-256: `af83183df01dc2a99618c30140b51ab97585b0944d84dc71404d9ba306a6d4bb`

Place it, keeping the exact file name, in the raw-data folder **before** running *Cell 1A*:

* Local execution: `output/01_Datos_Raw/` (create the folders if they do not exist).
* Google Colab: the `01_Datos_Raw` subfolder inside your `RUTA_BASE`.

*Cell 1A* detects the file as cached data and skips the Yahoo Finance download. You can check the download with `shasum -a 256 precios_100_2018-01-01_a_2026-11-27.parquet` (macOS/Linux).

Cached files in the data folders are reused: delete them (or set `FORZAR_DESCARGA = True`) only when you want to download again.

### Troubleshooting
* **`RuntimeError: No se pudo descargar: [...]` in *Cell 1A*.** Yahoo Finance fails intermittently. The notebook retries each ticker five times and stops if any is still missing, so that incomplete data is never saved. Just run the cell again.
* **Colab asks for Drive permissions or cannot find the folder.** Check the `RUTA_BASE` value in *Cell 1A* (Option A, step 2).
* **Slow run.** The Zone 5 walk-forward trains 24 windows per universe and feature variant; it is cached in the processed-data folder (`FORZAR_WF = True` forces retraining).

---

## Key Configurable Parameters

In *Cells 3A*, *4A*, and *5A*, operational parameters can be customized without altering the core pipeline logic:
* HORIZONTE_DIAS: Prediction and rebalancing window (7 days tactical or 21 days monthly).
* UMBRAL_PRECISION: Minimum probability threshold required from the classifier (0.55 – 0.60).
* MODO_UNIVERSO: Dynamic universe filter ('TODOS', 'SIN_TECH', 'SOLO_TECH', 'SECTORES', or 'TICKERS').
* TOP_K_ACCIONES: Maximum number of concurrent holdings in the portfolio (default 5).
* STOP_LOSS_PCT / FILTRO_VIX_MAX: Per-trade downside protection and macroeconomic volatility regime limits.
* INICIO_TEST_WF / VENTANA_TEST_DIAS (*Cell 5A*): First out-of-sample date and sessions per walk-forward window (default 2021-01-01 and 63).
* SIMULACIONES_MC / SEMILLAS_SENSIBILIDAD (*Cell 5A*): Monte Carlo portfolios (default 2,000) and seeds for the single-split sensitivity (default 10).

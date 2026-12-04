# Quantitative Portfolio Selection System vs. S&P 500 via Dual XGBoost Architecture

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

## Pipeline Architecture (4 Zones)

```mermaid
flowchart TD
    subgraph Z1 [Zone 1: Ingestion & Financial Diagnostics]
        A1[Yahoo Finance API<br/>2018 - 2026] --> A2[100 S&P 500 Stocks<br/>+ VOO Benchmark + ^VIX]
        A2 --> A3[Nominal Exploration, Simulator<br/>& Base-100 Sector Analysis]
    end

    subgraph Z2 [Zone 2: Stationary Feature Engineering]
        A2 --> B1[14 Scale-Free<br/>Technical Indicators]
        A2 --> B2[2 Exogenous ^VIX Factors<br/>ret_log_vix & vix_dist_sma20]
        B1 & B2 --> B3[Consolidated Matrix ~218,900 obs.<br/>+ Dual Targets 7d & 21d]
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

```

---

## Methodological Breakdown by Zone

1. *Zone 1 — Data Ingestion & Financial Diagnostics (1A – 1D):*
   * Automated download with local caching (.parquet) of daily adjusted series (2018–2026) for 100 representative equities across all 11 GICS sectors of the S&P 500, the *VOO* ETF, and the *^VIX* volatility index.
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

---

## Key Experimental Results (Out-of-Sample 2025–2026)

| Strategy / Universe | Ending Capital ($10k init.) | Total Return (%) | Annual CAGR (%) | Sharpe Ratio | Max Drawdown (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Dual Model NON-TECH (75 stocks)* | *$17,740.79* | *+77.41%* | *+38.78%* | *1.97* | *-5.75%* |
| *Dual Model WITH TECH (100 stocks)* | $13,780.59 | +37.81% | +20.12% | 0.76 | -12.38% |

---

## Thesis Poster

The results poster is available at the project root: [`poster_v1.pdf`](poster_v1.pdf). Its content is written in [`docs/results.md`](docs/results.md) and the PDF is regenerated (figures included) from the notebook outputs with:

```bash
pip install -r docs/requirements.txt   # requires Google Chrome
python docs/build_poster.py
```

---

## Execution Instructions

### Option A: Run on Google Colab (Recommended)
1. Download notebooks/Pipeline_Seleccion_Portafolio_XGBoost.ipynb from this repository.
2. Open the notebook in [Google Colab](https://colab.research.google.com/).
3. Mount your Google Drive in *Cell 1A* (the notebook automatically creates the directory structure for cached datasets, charts, and trained models).
4. Run all cells sequentially from *Zone 1* through *Zone 4* (Runtime -> Run all).

### Option B: Local Execution (Python 3.10+)
1. Clone this repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/quantitative-alpha-sp500-xgboost.git
   cd quantitative-alpha-sp500-xgboost
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\\Scripts\\activate
   pip install -r requirements.txt
   ```

3. Open Jupyter Notebook or VS Code, set BASE_DIR in *Cell 1A* to a local folder (e.g., ./output), and run the cells in order.

---

## Key Configurable Parameters

In *Cells 3A* and *4A*, operational hyperparameters can be customized without altering the core pipeline logic:
* HORIZONTE_DIAS: Prediction and rebalancing window (7 days tactical or 21 days monthly).
* UMBRAL_PRECISION: Minimum probability threshold required from the classifier (0.55 – 0.60).
* MODO_UNIVERSO: Dynamic universe filter ('TODOS', 'SIN_TECH', 'SOLO_TECH', 'SECTORES', or 'TICKERS').
* TOP_K_ACCIONES: Maximum number of concurrent holdings in the portfolio (default 5).
* STOP_LOSS_PCT / FILTRO_VIX_MAX: Per-trade downside protection and macroeconomic volatility regime limits.
